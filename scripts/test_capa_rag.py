"""실제 kordoc 색인, Sentence Transformer 및 RCA 인계 자료를 사용하는 회귀 테스트."""

import json
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from qdrant_client import QdrantClient
import upload_literature
import capa_sources
from capa_sources import CORPUS, ROOT, mark_page_boundaries, retrieve_evidence, search_passages
from capa_passages import TABLE_WARNING, pdf_passages, table_rows
from test_capa_review import load_review_code


def load_rca_handoff(notebook):
    cells = json.loads((ROOT / "notebooks" / notebook).read_text(encoding="utf-8"))["cells"]
    return next(o["metadata"]["capa_handoff"] for c in cells for o in c.get("outputs", [])
                if "capa_handoff" in o.get("metadata", {}))


def kgmp_chunk(chunk_id, text, *, scope="", heading="", **metadata):
    return dict(id=chunk_id, kind="GMP 고시", source="고시.pdf", text=text,
                scope=scope, heading=heading, **metadata)


def search_cause(text):
    return retrieve_evidence({"R1": {"근본원인 후보": text}})["R1"]


class LiteratureTests(unittest.TestCase):
    def test_cache_reparses_only_changed_files_and_recovers_from_corruption(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(upload_literature, "ROOT", root))
        paths = [root / f"{i}.xml" for i in (1, 2)]
        for path in paths:
            path.write_text(f"<article><article-meta><article-id pub-id-type='pmid'>{path.stem}</article-id>"
                            "</article-meta><body><sec><title>Methods</title><p>first</p></sec></body></article>")
        with patch.object(upload_literature, "passages", wraps=upload_literature.passages) as parse:
            for path in paths:
                self.assertEqual(upload_literature.cached_passages(path), [["Methods", "first"]])
            self.assertEqual(parse.call_count, 2)
            paths[1].write_text(paths[1].read_text().replace("first", "other"))
            self.assertEqual(upload_literature.cached_passages(paths[0]), [["Methods", "first"]])
            self.assertEqual(upload_literature.cached_passages(paths[1]), [["Methods", "other"]])
            self.assertEqual(parse.call_count, 3)
            for cache in (root / ".cache/literature-passages").glob("*.json"):
                cache.write_text("{")
            self.assertEqual(upload_literature.cached_passages(paths[0]), [["Methods", "first"]])
            self.assertEqual(parse.call_count, 4)

    def test_indented_entries_preserve_the_full_index(self):
        markdown = upload_literature.REFERENCES.read_text(encoding="utf-8")
        indented = "\n".join("  " + line if line[:1].isdigit() else line for line in markdown.splitlines())
        original = upload_literature.literature_chunks(markdown)
        self.assertEqual(upload_literature.literature_chunks(indented), original)
        self.assertEqual(len(original), sum(line[:1].isdigit() for line in markdown.splitlines()))

    def test_invalid_entries_fail_before_indexing_with_file_and_line(self):
        entry = "1. **제목** 요약 [PubMed 1](https://pubmed.ncbi.nlm.nih.gov/1/)"
        for invalid in (entry.replace("/1/", "/2/"), entry.replace("요약", " "), entry.replace("제목", " "),
                        entry.replace("1. **", "- **"), entry):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, r"campaign164_references\.md:3"):
                    upload_literature.literature_chunks("## 주제\n" + entry + "\n" + invalid)

    def test_exact_match_collects_every_pmid_with_the_same_summary(self):
        markdown = "\n".join(
            f"{i}. **제목 {i}** 같은 요약 [PubMed {i}](https://pubmed.ncbi.nlm.nih.gov/{i}/)"
            for i in (1, 2)
        )
        records = upload_literature.literature_chunks(markdown)
        _, _, matches = capa_sources._search_index("test", enumerate(records))
        self.assertEqual(matches["같은 요약"], [0, 1])


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(capa_sources, "ROOT", root))
        self.chunks = [kgmp_chunk(1, "기록을 확인한다.")]
        self.vectors = np.array([[1.0]], dtype=np.float32)
        self.encode = self.enterContext(patch.object(capa_sources, "_encode", return_value=self.vectors))
        self.cache_dir = root / ".cache/capa-embeddings"

    def test_locked_cache_is_recomputed_in_memory(self):
        capa_sources._passage_embeddings(self.chunks)
        cache, = self.cache_dir.glob("*.npy")
        with patch.object(np, "load", side_effect=PermissionError(cache)):
            self.assertIs(capa_sources._passage_embeddings(self.chunks), self.vectors)
        np.testing.assert_array_equal(capa_sources._passage_embeddings(self.chunks), self.vectors)
        self.assertEqual(self.encode.call_count, 2)

    def test_cache_replace_denied_returns_vectors_and_cleans_up(self):
        with patch.object(Path, "replace", side_effect=PermissionError):
            self.assertIs(capa_sources._passage_embeddings(self.chunks), self.vectors)
        self.assertEqual(list(self.cache_dir.iterdir()), [])
        self.encode.assert_called_once()


class QdrantIndexTests(unittest.TestCase):
    def test_collection_points_reads_all_pages_with_only_requested_fields(self):
        from qdrant_client import models

        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        client.create_collection("pages", vectors_config=models.VectorParams(size=1, distance=models.Distance.COSINE))
        client.upload_points("pages", (
            models.PointStruct(id=i, vector=[1.0], payload={"pmid": str(i), "text": "본문"})
            for i in range(257)
        ))
        points = list(capa_sources.collection_points(client, "pages", ["pmid"]))
        self.assertEqual([point.payload for point in points], [{"pmid": str(i)} for i in range(257)])
        self.assertTrue(all(point.vector is None for point in points))

    def test_partial_upload_resumes_and_complete_collection_is_reused(self):
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        self.enterContext(patch.object(capa_sources, "_qdrant_client", return_value=client))
        chunks = [kgmp_chunk(i, str(i), warning="") for i in range(2)]
        vectors = np.eye(2, dtype=np.float32)
        with patch.object(capa_sources, "_passage_embeddings", return_value=vectors):
            collection = capa_sources._index_collection(chunks)
            client.delete(collection, points_selector=[1], wait=True)
            self.assertEqual(capa_sources._index_collection(chunks), collection)
        with patch.object(capa_sources, "_passage_embeddings", side_effect=AssertionError):
            self.assertEqual(capa_sources._index_collection(chunks), collection)
        result = client.retrieve(collection, ids=[1])
        self.assertEqual(result[0].payload, chunks[1])


class TableTests(unittest.TestCase):
    def test_following_notes_stay_with_the_table_and_keep_its_warning(self):
        table = {"cols": 2, "hasHeader": True, "cells": [
            [{"text": label, "colSpan": 1, "rowSpan": 1} for label in row]
            for row in (("조건", "기준"), ("작업 시", "5 주1)"))
        ]}
        notes = ["주1) 작업 시작 시", "참고 2) 별도 지침 적용"]
        body = "작업 내역을 기록한다."
        for has_header in (True, False):
            with self.subTest(has_header=has_header):
                blocks = [{"type": "table", "table": dict(table, hasHeader=has_header)}]
                blocks.extend({"type": "paragraph", "text": text} for text in [*notes, body])
                row, following = pdf_passages(blocks)
                self.assertEqual(row[0].splitlines()[-2:], notes)
                self.assertEqual(row[2], "" if has_header else TABLE_WARNING)
                self.assertEqual(following, (body, "", ""))

    def test_incomplete_grid_is_marked_for_manual_review(self):
        table = {"cols": 2, "hasHeader": True, "cells": [
            [{"text": "등급", "colSpan": 1, "rowSpan": 1}, {"text": "작업 시", "colSpan": 1, "rowSpan": 1}],
            [{"text": "B", "colSpan": 1, "rowSpan": 1}],
        ]}
        self.assertEqual(table_rows(table, "시험 조건", [])[0][1], TABLE_WARNING)


class HeadingTests(unittest.TestCase):
    def test_article_paragraphs_keep_their_numbered_items_and_reset_at_siblings(self):
        article = "제3조의2(적합판정 대상 완제의약품의 세부제형)"
        first = "① 세부 제형을 구분한다."
        texts = [f"{article} {first}", "1. 첫째 항의 기준이다.",
                 "② 제1항에 따른 세부 제형의 기준은 다음 각 호와 같다.",
                 "1. 공정특성은 다음 각 목과 같다.", "가. 무균", "2. 물질특성을 구분한다.",
                 "③ 다음 항이다.", "1. 새 항의 기준이다.", "제4조(세부사항)"]
        chunks = [kgmp_chunk(i, text, location="PDF 3쪽" if i < 4 else "PDF 4쪽")
                  for i, text in enumerate(texts)]
        passages = list(search_passages(chunks))
        self.assertEqual([c["text"] for c in passages], texts)
        parents = [[p["text"] for p in c["clause_context"]] for c in passages]
        self.assertEqual(parents[1], [article, first])
        self.assertEqual(parents[4], [article, texts[2], texts[3]])
        self.assertEqual(parents[5], [article, texts[2]])
        self.assertEqual(parents[6], [article])
        self.assertEqual(parents[7], [article, texts[6]])
        self.assertEqual(parents[8], [])

    def test_parent_items_continue_across_pages_and_end_at_siblings_and_appendices(self):
        texts = ["5.4 출발물질", "다. 공급업체를 평가한다.", "1) 주성분", "가) 공급망을 확인한다.",
                 "평가 결과를 기록한다.", "2) 첨가제", "기준을 검토한다.", "새 별표의 본문이다."]
        chunks = [kgmp_chunk(i, text, scope="별표 A" if i < 7 else "별표 B",
                             location="PDF 1쪽" if i < 2 else "PDF 2쪽")
                  for i, text in enumerate(texts)]
        paths = {c["id"]: [item["id"] for item in c["clause_context"]] for c in search_passages(chunks)}
        self.assertEqual(paths[4], [0, 1, 2, 3])
        self.assertEqual(paths[6], [0, 1, 5])
        self.assertEqual(paths[7], [])

    def test_section_labels_supply_context_and_substantive_headings_remain_citable(self):
        texts = ["1. 범위", "이 조항은 타정기에 적용한다.", "2. 설정값을 확인할 것"]
        chunks = [kgmp_chunk(i, text, scope="완제의약품", heading=text if i == 2 else "")
                  for i, text in enumerate(texts)]
        passages = list(search_passages(chunks))
        self.assertEqual([(c["id"], c["heading"]) for c in passages], [(1, "1. 범위"), (2, texts[2])])


class PassageTests(unittest.TestCase):
    def test_page_break_keeps_real_list_labels_and_preserves_existing_warnings(self):
        def page_chunk(chunk_id, page, text, warning=""):
            return kgmp_chunk(chunk_id, text, scope="별표", location=f"PDF {page}쪽", warning=warning)

        left = page_chunk(1, 1, "기준을 충족해야 한", "기존 경고")
        right = page_chunk(2, 2, "다. 다음 조건도 적용한다.")
        sibling = page_chunk(3, 3, "다. 점안제")
        mark_page_boundaries([left, right, sibling])
        for chunk in (left, right):
            self.assertIn("PDF 1쪽 · PDF 2쪽", chunk["warning"])
        self.assertIn("기존 경고", left["warning"])
        self.assertFalse(sibling["warning"])
        following = page_chunk(4, 2, "결과를 기록한다.")
        paths = list(search_passages([left, right, following]))
        self.assertNotIn(right["id"], [item["id"] for item in paths[-1]["clause_context"]])

    def test_list_labels_and_short_items_survive_sentence_splitting(self):
        blocks = [
            {"type": "list", "text": "다. 점안제"},
            {"type": "list", "text": "라. 기준은 4.1에 따른다. 매일 확인한다."},
            {"type": "paragraph", "text": "보류"},
        ]
        self.assertEqual([text for text, _, _ in pdf_passages(blocks)],
                         ["다. 점안제", "라. 기준은 4.1에 따른다.", "매일 확인한다.", "보류"])

    def test_footer_and_image_do_not_become_part_of_the_last_passage(self):
        blocks = [
            {"type": "paragraph", "text": "이 경우 그"},
            {"type": "paragraph", "text": "법제처"},
            {"type": "paragraph", "text": "2\t국가법령정보센터"},
            {"type": "image", "text": "image_001.png"},
        ]
        self.assertEqual(list(pdf_passages(blocks)), [("이 경우 그", "", "")])


@unittest.skipUnless(CORPUS.is_file(), "kordoc 검색 자료를 먼저 생성하세요.")
class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        client = QdrantClient(":memory:")
        cls.addClassCleanup(client.close)
        cls.enterClassContext(patch.object(capa_sources, "_qdrant_client", return_value=client))
        capa_sources._load_index.cache_clear()
        cls.addClassCleanup(capa_sources._load_index.cache_clear)
        upload_literature.main()
        cls.code = load_review_code()
        cls.addClassCleanup(cls.code["review_executor"].shutdown)
        cls.source_kinds = set()
        cls.chunks_by_location = defaultdict(list)
        for chunk in json.loads(CORPUS.read_text(encoding="utf-8"))["chunks"]:
            cls.source_kinds.add(chunk["kind"])
            if chunk["kind"] == "manifacture":
                cls.chunks_by_location[chunk["location"]].append(chunk)

    def test_every_source_has_passages_with_unique_citation_ids(self):
        corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        chunks = corpus["chunks"]
        sources = {p.relative_to(ROOT).as_posix() for p in capa_sources.source_files()}
        self.assertEqual({c["source"] for c in chunks}, sources)
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))

    def test_climate_record_query_finds_recording_instruction_in_top_five_sop_hits(self):
        hits = search_cause("작업장의 기온과 공기 중 수분을 측정한 내역이 없다.")
        sop_ids = [hit["id"] for hit in hits if hit["kind"] == "합성 SOP"]
        self.assertIn("SOP-FAC-005-3-s1", sop_ids[:5])

    def test_multiple_causes_share_an_encoding_call_and_keep_their_rankings(self):
        queries = {"R1": "셋업 초기 설정값", "R2": "환경 기록부"}
        expected = {key: [hit["id"] for hit in search_cause(text)] for key, text in queries.items()}
        with patch.object(capa_sources, "_encode", wraps=capa_sources._encode) as encode:
            hits = retrieve_evidence({key: {"근본원인 후보": text} for key, text in queries.items()})
            encode.assert_called_once_with(list(queries.values()), "query: ")
        self.assertEqual({key: [hit["id"] for hit in items] for key, items in hits.items()}, expected)
        with patch.object(capa_sources, "_encode") as encode:
            self.assertEqual(capa_sources.retrieve_effectiveness_evidence({}), {})
            encode.assert_not_called()

    def test_literature_summary_preserves_pubmed_source(self):
        records = upload_literature.literature_chunks(upload_literature.REFERENCES.read_text(encoding="utf-8"))
        record = records[0]
        hits = [hit for hit in search_cause(record["text"]) if hit["kind"] == "논문 요약"]
        self.assertEqual(hits[0], record)
        self.assertEqual(record["location"], f"https://pubmed.ncbi.nlm.nih.gov/{record['pmid']}/")

    def test_published_literature_is_searchable_without_local_references_or_upload(self):
        search_cause("셋업 초기 설정값")
        with patch.object(upload_literature, "REFERENCES", Path("/missing")), patch.object(
            capa_sources, "_index_collection", side_effect=AssertionError("검색 중 재적재")
        ):
            results = search_cause("타정 중량 편차")
        self.assertIn("논문 요약", {hit["kind"] for hit in results})

    def test_approved_environment_action_retrieves_its_observation_record(self):
        key = ("R1", "CA")
        hits = capa_sources.retrieve_effectiveness_evidence({
            key: "타정실 교대 시작 시 온도와 상대습도를 측정하고 환경 기록부에 적는다.",
        })[key]
        sources, _, _ = self.code["group_citation_sources"](hits)
        expected = self.source_kinds | {"논문 요약"}
        references = upload_literature.literature_chunks(upload_literature.REFERENCES.read_text(encoding="utf-8"))
        if any(upload_literature.fulltext_files(references)):
            expected.add("논문 본문")
        self.assertEqual({hit["kind"] for hit in hits}, expected)
        self.assertIn("환경 기록부", sources["SOP-FAC-005-3-s1"]["text"])

    def test_report_metadata_does_not_change_retrieval(self):
        causes = {"R1": {"근본원인 후보": "셋업 초기 설정값"}}
        expected, _, _ = self.code["group_citation_sources"](retrieve_evidence(causes)["R1"])
        self.assertTrue(expected)
        request = self.code["prepare_draft_request"]({"code": 99, "process": "다른 공정"}, causes)
        self.assertEqual(request.payload["원인별 검색 구절"]["R1"], list(expected.values()))

    def test_clause_context_retrieves_the_original_passage(self):
        hits = search_cause("주성분 제조업체 평가에서 발견된 결함에 필요한 시정 및 예방조치는 시행되어야 한다.")
        regulations = [hit for hit in hits if hit["kind"] == "manifacture"]
        top_five = {hit["id"]: hit["text"] for hit in regulations[:5]}
        self.assertEqual(top_five.get("KGMP-p320-s10"), "필요한 시정 및 예방조치는 시행되어야 한다.", top_five)

    def test_table_values_keep_conditions_and_footnotes(self):
        sections = [c for c in self.chunks_by_location["PDF 19쪽"] if "등급 = B" in c["text"]]
        self.assertEqual(len(sections), 1)
        row = sections[0]
        self.assertFalse(row["warning"])
        for term in ("비 작업 시 / 0.5㎛ = 3,520", "작업 시 / 0.5㎛ = 352,000", "주1) 5㎛"):
            self.assertIn(term, row["text"])
        self.assertTrue(any(c["warning"] == TABLE_WARNING for c in self.chunks_by_location["PDF 21쪽"]))

    def test_short_pdf_list_items_are_searchable_with_their_labels(self):
        for text in ("다. 독소", "다. 점안제", "다. 세팔로스포린제제"):
            with self.subTest(text=text):
                hits = search_cause(text)
                self.assertIn(("PDF 3쪽", text), [(hit["location"], hit["text"]) for hit in hits])

    def test_split_condition_requires_both_pdf_pages(self):
        cases = [
            (2, "이 경우 그", "PDF 2쪽 · PDF 3쪽"),
            (3, "다음 유효기간 연장을 위한", "PDF 2쪽 · PDF 3쪽"),
            (135, '4) "첨단바이오융복합제제', "PDF 135쪽 · PDF 136쪽"),
            (136, "다. 다만, 주된 기능이", "PDF 135쪽 · PDF 136쪽"),
            (144, "다. 출발물질 및 개별 또는 소량", "PDF 144쪽 · PDF 145쪽"),
            (145, "한하여 제조업체가", "PDF 144쪽 · PDF 145쪽"),
        ]
        for page, start, boundary in cases:
            with self.subTest(page=page, start=start):
                chunk, = [c for c in self.chunks_by_location[f"PDF {page}쪽"] if c["text"].startswith(start)]
                passage_id, text = chunk["id"], chunk["text"]
                hits = search_cause(text)
                sources, excluded, notice = self.code["group_citation_sources"](hits)
                hit = next((item for item in hits if item["id"] == passage_id), None)
                self.assertIsNotNone(hit, passage_id)
                self.assertNotIn(passage_id, sources)
                self.assertIn(boundary, hit["warning"])
                self.assertIn(boundary, notice)
                basis = self.code["Basis"](reason="인용 검증", sentence_ids=[passage_id])
                with self.assertRaisesRegex(ValueError, passage_id):
                    self.code["format_basis"](basis, sources, "R1", "CA", excluded=excluded)

    def test_tablet_rca_returns_setup_sop_and_kgmp(self):
        report = load_rca_handoff("rca_batches/RCA_product17_batch370.ipynb")
        causes = self.code["validated_causes"](report)
        hits = retrieve_evidence(causes)["RC-MET-A"]
        self.assertTrue(any(h["source"].endswith("/SOP-TAB-001.md") and "초기 설정값" in h["location"]
                            for h in hits))
        self.assertTrue(any(h["kind"] == "manifacture" for h in hits))

    def test_default_review_uses_campaign_164_deviation(self):
        report = self.code["rca"]
        self.assertEqual(report["case_key"], "product13_batch851")
        self.assertIn("캠페인 164", report["observed_problem"])
        causes = self.code["validated_causes"](report)
        self.assertEqual(set(causes), {"RC-MET-A", "RC-MEA"})
        request = self.code["prepare_draft_request"](report, causes)
        for cause_id in causes:
            self.assertTrue(request.payload["원인별 검색 구절"][cause_id])

    def test_weekly_feeder_change_is_held_after_support_review(self):
        report = {"code": 17, "process": "타정", "rc_verdict": [
            {"cause_id": "R1", "RC 판정": "채택", "근본원인 후보": "피더 교체 점검표에 정렬 확인 항목이 누락됨",
             "검증 근거": "교체 기록과 점검표 대조"}]}

        def respond(schema, prompt, payload, rejected=None):
            if schema is self.code["SupportReview"]:
                item, = payload
                passage, = item["직접 인용 원문"]
                self.assertIn("육안 점검에서 마모·흠집이 확인되면 교체한다.", passage["text"])
                self.assertNotIn("매주", passage["text"])
                self.assertEqual(item["조치"], "매주 피더를 교체한다.")
                return schema(actions=[dict(cause_id="R1", code="CA", supported=False)])
            hits = payload["원인별 검색 구절"]["R1"]
            hit = next(h for h in hits if h["source"].endswith("/SOP-ENG-010.md") and "마모" in h["text"])
            basis = {"reason": "노후 부품 관리 검토", "sentence_ids": [hit["id"]]}
            return schema(actions=[dict(cause_id="R1", ca="매주 피더를 교체한다.", pa="다른 라인도 검토한다.",
                                        ca_basis=basis, pa_basis={"reason": "확대 적용 검토", "sentence_ids": []})])

        with patch.dict(self.code, request_actions=respond):
            draft = self.code["generate_capa_draft"](report)
        self.assertEqual(draft.iloc[0]["CA 초안"], "제안 보류")
        self.assertEqual(draft.iloc[0]["PA 초안"], "제안 보류")
        self.assertIn("적용 범위", draft.iloc[0]["CA 생성 근거"])



if __name__ == "__main__":
    unittest.main()
