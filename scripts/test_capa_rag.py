"""실제 kordoc 색인과 RCA 인계 자료를 사용하는 오프라인 회귀 테스트."""

import json
import unittest
from unittest.mock import patch

from capa_sources import CORPUS, ROOT, retrieve_evidence, search_passages
from capa_passages import TABLE_WARNING, pdf_passages, table_rows
from test_capa_review import load_review_code


class TableTests(unittest.TestCase):
    def test_incomplete_grid_is_marked_for_manual_review(self):
        table = {"cols": 2, "hasHeader": True, "cells": [
            [{"text": "등급", "colSpan": 1, "rowSpan": 1}, {"text": "작업 시", "colSpan": 1, "rowSpan": 1}],
            [{"text": "B", "colSpan": 1, "rowSpan": 1}],
        ]}
        self.assertEqual(table_rows(table, "시험 조건", [])[0][1], TABLE_WARNING)


class HeadingTests(unittest.TestCase):
    def test_section_labels_supply_context_and_substantive_headings_remain_citable(self):
        texts = ["1. 범위", "이 조항은 타정기에 적용한다.", "2. 설정값을 확인할 것"]
        chunks = [dict(id=i, kind="KGMP", source="고시.pdf", scope="완제의약품", text=text,
                       heading=text if i == 2 else "") for i, text in enumerate(texts)]
        passages = list(search_passages(chunks))
        self.assertEqual([(c["id"], c["heading"]) for c in passages], [(1, "1. 범위"), (2, texts[2])])


class PassageTests(unittest.TestCase):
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
        cls.code = load_review_code()
        cls.chunks = json.loads(CORPUS.read_text(encoding="utf-8"))["chunks"]

    def test_table_values_keep_conditions_and_footnotes(self):
        sections = [c for c in self.chunks if c["location"] == "PDF 19쪽" and "등급 = B" in c["text"]]
        self.assertEqual(len(sections), 1)
        row = sections[0]
        self.assertFalse(row["warning"])
        for term in ("비 작업 시 / 0.5㎛ = 3,520", "작업 시 / 0.5㎛ = 352,000", "주1) 5㎛"):
            self.assertIn(term, row["text"])
        self.assertTrue(any(c["location"] == "PDF 21쪽" and c["warning"] == TABLE_WARNING
                            for c in self.chunks))

    def test_short_pdf_list_items_are_searchable_with_their_labels(self):
        for text in ("다. 독소", "다. 점안제", "다. 세팔로스포린제제"):
            with self.subTest(text=text):
                hits = retrieve_evidence({"R1": {"근본원인 후보": text}})["R1"]
                self.assertIn(("PDF 3쪽", text), [(hit["location"], hit["text"]) for hit in hits])

    def test_split_condition_requires_both_pdf_pages(self):
        cases = [
            (2, "이 경우 그", "PDF 2쪽 · PDF 3쪽"),
            (3, "다음 유효기간 연장을 위한", "PDF 2쪽 · PDF 3쪽"),
            (144, "다. 출발물질 및 개별 또는 소량", "PDF 144쪽 · PDF 145쪽"),
            (145, "한하여 제조업체가", "PDF 144쪽 · PDF 145쪽"),
        ]
        for page, start, boundary in cases:
            with self.subTest(page=page, start=start):
                chunk, = [c for c in self.chunks if c["location"] == f"PDF {page}쪽"
                          and c["text"].startswith(start)]
                passage_id, text = chunk["id"], chunk["text"]
                hits = retrieve_evidence({"R1": {"근본원인 후보": text}})["R1"]
                sources, notice = self.code["group_citation_sources"](hits)
                self.assertIn(passage_id, [hit["id"] for hit in hits])
                self.assertNotIn(passage_id, sources)
                self.assertIn(boundary, next(hit["warning"] for hit in hits if hit["id"] == passage_id))
                self.assertIn(boundary, notice)

    def test_tablet_rca_returns_setup_sop_and_common_kgmp(self):
        notebook = ROOT / "notebooks/rca_batches/RCA_product17_batch370.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        report = next(o["metadata"]["capa_handoff"] for c in cells for o in c.get("outputs", [])
                      if "capa_handoff" in o.get("metadata", {}))
        causes = self.code["validated_causes"](report)
        hits = retrieve_evidence(causes, report)["RC-MET-A"]
        self.assertTrue(any(h["source"].endswith("/SOP-TAB-001.md") and "초기 설정값" in h["location"]
                            for h in hits))
        regulations = [h for h in hits if h["kind"] == "KGMP"]
        self.assertTrue(regulations)
        self.assertTrue(regulations[0]["scope"].startswith(("[별표 13]", "[별표 17]")))
        self.assertTrue(any("공정변수" in h["text"] for h in regulations))

    def test_weekly_feeder_change_is_only_a_proposal(self):
        report = {"rc_verdict": self.code["rca"]["rc_verdict"][:1]}

        def respond(schema, prompt, payload, rejected=None):
            hits = payload["원인별 검색 구절"]["R1"]
            hit = next(h for h in hits if h["source"].endswith("/SOP-ENG-010.md") and "마모" in h["text"])
            basis = {"reason": "노후 부품 관리 검토", "sentence_ids": [hit["id"]]}
            return schema(actions=[dict(cause_id="R1", ca="매주 피더를 교체한다.", pa="다른 라인도 검토한다.",
                                        ca_basis=basis, pa_basis={"reason": "확대 적용 검토", "sentence_ids": []})])

        with patch.dict(self.code, request_actions=respond):
            draft = self.code["generate_capa_draft"](report)
        source, reason = draft.iloc[0]["CA 생성 근거"].split("RCA 기반 제안 이유:", 1)
        self.assertIn("육안 점검에서 마모·흠집이 확인되면 교체한다.", source)
        self.assertNotIn("매주", source)
        self.assertNotIn("피더", source)
        self.assertEqual(draft.iloc[0]["CA 초안"], "매주 피더를 교체한다.")
        self.assertEqual(reason.strip(), "노후 부품 관리 검토")


if __name__ == "__main__":
    unittest.main()
