"""CAPA 문서의 출처를 보존하고 채택 원인별로 관련 구절을 검색합니다."""

import hashlib
import json
import os
import re
from functools import lru_cache
from heapq import nlargest
from itertools import groupby, pairwise
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / ".cache/capa-kordoc-v5.json"
LITERATURE_ALIASES = ("capa_literature", "capa_fulltext")
BUILD_COMMAND = "uv run --link-mode copy --script scripts/build_kordoc_corpus.py"
MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
PASSAGE_PREFIX = "passage: "
SECTION_NUMBER = r"(?P<number>\d+(?:\.\d+)*)\.?\s+"
_NUMBERED_TITLE = re.compile(SECTION_NUMBER + r"(?P<label>.+)")
_COMMON_TITLES = {"범위", "적용범위", "적용 범위", "목적", "원칙", "개요", "용어", "일반사항", "일반 사항"}
_REQUIREMENT = re.compile(
    r"[.!?]$|(?:다|세요| 것|필수|금지|엄수|요망|해야 함|하여야 함)$|"
    r"경우|이상|이하|초과|미만|매일|매주|마다|\d+\s*(?:회|분|시간|일|개월)"
)


def source_files():
    pdfs = sorted((ROOT / "data/KGMP").glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("data/KGMP에서 PDF 원문을 찾을 수 없습니다.")
    sops = sorted((ROOT / "data/synthetic/sop").glob("*.md"))
    return [*pdfs, *sops]


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def _clause_level(chunk):
    text = chunk["text"]
    # 표 행과 쪽 경계에서 종결음절인지 불명확한 '다.'는 상위 항목이 될 수 없다.
    if "\n" in text or chunk.get("ambiguous_list_marker"):
        return None
    if re.match(r"^제\d+조(?:의\d+)?\(", text):
        return 0
    if number := re.match(SECTION_NUMBER, text):
        # 본문의 '1.'은 호이고 별표의 '5.4'는 '5.'의 하위 절이다.
        return 1 + number["number"].count(".") if chunk["scope"] else 2
    if re.match(r"^[①-⑳]", text):
        return 8 if chunk["scope"] else 1
    for pattern, level in ((r"^[가-힣]\.\s", 9), (r"^\d+\)\s", 10), (r"^[가-힣]\)\s", 11)):
        if re.match(pattern, text):
            return level
    return None


def kgmp_clause_context(section):
    """본문의 조·항·호·목과 별표의 절 번호에 따라 상위 구절과 출처를 보존한다."""
    parents = {}
    for chunk in section:
        level = _clause_level(chunk)
        if level is not None:
            parents = {depth: item for depth, item in parents.items() if depth < level}
        yield dict(chunk, clause_context=list(parents.values()))
        if level is None:
            continue
        parent = {key: chunk[key] for key in ("id", "text", "location", "warning") if key in chunk}
        parents[level] = parent
        if level == 0 and not chunk["scope"]:
            # 조 제목과 첫 항이 같은 구절이면 다음 항에도 남을 제목만 따로 둔다.
            parts = re.split(r"(?<=\))\s*(?=[①-⑳])", chunk["text"], maxsplit=1)
            if len(parts) == 2:
                parent["text"] = parts[0]
                parents[1] = dict(parent, text=parts[1])


def _is_section_title(text, heading, appendix_title):
    numbered = _NUMBERED_TITLE.fullmatch(text)
    label = numbered["label"] if numbered else text
    if label in _COMMON_TITLES or text == appendix_title:
        return True
    # 번호가 있는 제목에도 지시·조건·수치가 있으면 인용할 수 있다.
    return numbered is not None and heading == text and not _REQUIREMENT.search(label)


def search_passages(chunks):
    """절 이름은 본문의 검색 문맥으로 넘기고 문장 ID는 원래 값을 유지한다."""
    for (kind, _, scope), section in groupby(chunks, key=itemgetter("kind", "source", "scope")):
        if kind == "합성 SOP":
            yield from section
            continue
        title = previous_heading = ""
        appendix_title = scope.partition("] ")[2]
        for chunk in kgmp_clause_context(section):
            heading, text = chunk["heading"], chunk["text"]
            if heading and heading != previous_heading:
                title = ""
            previous_heading = heading
            if _is_section_title(text, heading, appendix_title):
                title = text
                continue
            chunk["heading"] = title or heading
            yield chunk


def mark_page_boundaries(chunks):
    for left, right in pairwise(chunks):
        if (left["kind"] == "합성 SOP" or right["kind"] == "합성 SOP" or left["source"] != right["source"]
                or left["location"] == right["location"]):
            continue
        end, start = left["text"].rstrip(), right["text"].lstrip()
        if end.endswith((".", "!", "?")):
            continue
        # '말한' + '다. 다만, …'처럼 한글 뒤의 '다.'는 종결음절과 항목 기호가 겹친다.
        if re.search(r"[가-힣]$", end) and re.match(r"^다\.(?:\s|$)", start):
            right["ambiguous_list_marker"] = True
        elif re.match(r"^(?:[가-하]|\d+)[.)]\s|^[①-⑳]", start):
            continue
        warning = f"쪽 경계 원문 확인 필요 ({left['location']} · {right['location']})"
        for chunk in (left, right):
            chunk["warning"] = " · ".join(filter(None, (chunk["warning"], warning)))


@lru_cache(maxsize=1)
def _embedding_model():
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as model_logging

    options = dict(revision=MODEL_REVISION, cache_folder=str(ROOT / ".cache/huggingface"))
    show_progress = model_logging.is_progress_bar_enabled()
    if show_progress:
        model_logging.disable_progress_bar()
    try:
        try:
            return SentenceTransformer(MODEL_ID, local_files_only=True, **options)
        except OSError:
            return SentenceTransformer(MODEL_ID, **options)
    finally:
        if show_progress:
            model_logging.enable_progress_bar()


def _encode(texts, prefix):
    return _embedding_model().encode(
        texts, prompt=prefix, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )


def _passage_embeddings(chunks):
    import numpy as np

    texts = []
    for chunk in chunks:
        parents = [item["text"] for item in chunk.get("clause_context", [])]
        context = parents or [chunk["scope"].partition("\n")[0].lstrip("# "), chunk["heading"]]
        texts.append(" ".join(dict.fromkeys([*context, chunk["text"]])).strip())
    key = json.dumps([MODEL_ID, MODEL_REVISION, PASSAGE_PREFIX, texts], ensure_ascii=False).encode()
    cache = ROOT / ".cache/capa-embeddings" / (hashlib.sha256(key).hexdigest() + ".npy")
    try:
        return np.load(cache, allow_pickle=False)
    except FileNotFoundError:
        pass
    except PermissionError:
        # 캐시를 읽을 수 없으면 이번 Qdrant 적재에 쓸 벡터를 다시 계산한다.
        return _encode(texts, PASSAGE_PREFIX)

    embeddings = _encode(texts, PASSAGE_PREFIX)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as directory:
            tmp = Path(directory) / cache.name
            np.save(tmp, embeddings, allow_pickle=False)
            tmp.replace(cache)
    except PermissionError:
        # 캐시 저장에 실패해도 계산한 벡터로 적재할 수 있다.
        pass
    return embeddings


@lru_cache(maxsize=1)
def _qdrant_client():
    from dotenv import dotenv_values
    from qdrant_client import QdrantClient

    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    url, key = config.get("QDRANT_URL"), config.get("QDRANT_API_KEY")
    if not url or not key:
        raise ValueError("프로젝트 .env에 QDRANT_URL과 QDRANT_API_KEY를 설정하세요.")
    return QdrantClient(url=url, api_key=key, timeout=60)


def _document_filter(source):
    if source.startswith("data/KGMP/"):
        return "document_id", hashlib.sha256(source.encode()).hexdigest()[:24]
    return "source", source


def _index_collection(chunks, *, prefix="capa_passages_"):
    from qdrant_client import models
    from qdrant_client.http.exceptions import UnexpectedResponse

    # 같은 버전의 자료는 같은 포인트 ID를 사용해 중단된 적재를 재시도할 수 있다.
    storage_version = 2 if any(c["source"].startswith("data/KGMP/") for c in chunks) else 1
    version = json.dumps([storage_version, MODEL_ID, MODEL_REVISION, PASSAGE_PREFIX, chunks],
                         ensure_ascii=False, sort_keys=True).encode()
    collection = prefix + hashlib.sha256(version).hexdigest()[:24]
    client = _qdrant_client()
    exists = client.collection_exists(collection)
    if exists and client.count(collection, exact=True).count == len(chunks):
        if storage_version == 2 and "kind" not in client.get_collection(collection).payload_schema:
            client.create_payload_index(collection, "kind", models.PayloadSchemaType.KEYWORD, wait=True)
        return collection

    vectors = _passage_embeddings(chunks)
    if not exists:
        try:
            client.create_collection(collection, vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE))
        except UnexpectedResponse as error:
            if error.status_code != 409:
                raise
    filters = {source: _document_filter(source) for source in {c["source"] for c in chunks}}
    fields = {field for field, _ in filters.values()}
    if storage_version == 2:
        fields.add("kind")
    for field in sorted(fields):
        client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD, wait=True)

    def points():
        for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            payload = chunk.copy()
            field, value = filters[payload.pop("source")]
            payload[field] = value
            yield models.PointStruct(id=i, vector=vector.tolist(), payload=payload)

    client.upload_points(collection, points(), batch_size=64, wait=True)
    if client.count(collection, exact=True).count != len(chunks):
        raise RuntimeError(f"Qdrant 색인의 구절 수가 원문과 다릅니다. {collection}")
    return collection


@lru_cache(maxsize=1)
def _load_index(corpus_stamp, source_stamps):
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    current = fingerprints(path for path, _, _ in source_stamps)
    kgmp_only = all(path.startswith("data/KGMP/") for path in current)
    expected = {path: digest for path, digest in corpus["sources"].items()
                if not kgmp_only or path.startswith("data/KGMP/")}
    if expected != current:
        raise ValueError(f"원문이 변경되었습니다. 검색 자료를 갱신하세요. {BUILD_COMMAND}")
    chunks = [chunk for chunk in corpus["chunks"] if chunk["source"] in current]
    mark_page_boundaries(chunks)
    chunks = list(search_passages(chunks))
    prefix = "capa_kgmp_" if kgmp_only else "capa_passages_"
    collection = _index_collection(chunks, prefix=prefix)
    publish_aliases(_qdrant_client(), {prefix.removesuffix("_"): collection})
    return _search_index(collection, enumerate(chunks))


def _search_index(collection, records):
    sources = {}
    matches = {}
    for point_id, payload in records:
        sources[payload["source"]] = None
        matches.setdefault(payload["text"], []).append(point_id)
    return collection, list(sources), matches


def _query_passages(collection, sources, exact_ids, vector):
    from qdrant_client import models

    filters = [(models.FieldCondition(key=field, match=models.MatchValue(value=value)), 5)
               for field, value in map(_document_filter, sources)]
    # 일치 구절은 유사도 상위 5개 밖에도 있을 수 있다. 문서별 점수 보정 전에 모두 가져온다.
    if exact_ids:
        filters.append((models.HasIdCondition(has_id=exact_ids), len(exact_ids)))
    query = vector.tolist()
    requests = [models.QueryRequest(query=query, filter=models.Filter(must=[condition]),
                                    params=models.SearchParams(exact=True), limit=limit, with_payload=True)
                for condition, limit in filters]
    return _qdrant_client().query_batch_points(collection, requests=requests)


def _rank_passages(collection, sources, exact_ids, exact_text, vector):
    results = _query_passages(collection, sources, exact_ids, vector)
    best_by_source = {source: result.points[0].score for source, result in zip(sources, results)
                      if result.points}
    documents = {value: source for source in sources
                 for field, value in [_document_filter(source)] if field == "document_id"}
    by_kind = {}
    for result in results:
        for point in result.points:
            chunk, score = point.payload, point.score
            if "document_id" in chunk:
                chunk = chunk.copy()
                chunk["source"] = documents[chunk.pop("document_id")]
            if chunk["kind"] == "합성 SOP":
                score = (score + best_by_source[chunk["source"]]) / 2
            rank = (chunk["text"] == exact_text, score, -point.id)
            by_kind.setdefault(chunk["kind"], {})[point.id] = (rank, chunk)
    passages = []
    for candidates in by_kind.values():
        for _, chunk in nlargest(5, candidates.values(), key=itemgetter(0)):
            passages.append(dict(chunk, text=chunk["warning"] or chunk["text"]))
    return passages


def collection_aliases(client):
    return {entry.alias_name: entry.collection_name for entry in client.get_aliases().aliases}


def publish_aliases(client, targets):
    from qdrant_client import models

    current = collection_aliases(client)
    operations = []
    for alias, collection in targets.items():
        if current.get(alias) == collection:
            continue
        if alias in current:
            operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
        if collection:
            operations.append(models.CreateAliasOperation(create_alias=models.CreateAlias(
                alias_name=alias, collection_name=collection)))
    if operations:
        client.update_collection_aliases(change_aliases_operations=operations)


def collection_points(client, collection, fields):
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=256, offset=offset,
                                       with_payload=fields, with_vectors=False)
        yield from points
        if offset is None:
            return


@lru_cache(maxsize=4)
def _published_index(client, collection):
    points = collection_points(client, collection, ["source", "text"])
    return _search_index(collection, ((point.id, point.payload) for point in points))


def _retrieve_queries(queries):
    queries = list(queries)
    if not queries:
        return {}
    if not CORPUS.is_file():
        raise FileNotFoundError(f"KGMP·SOP 검색 자료를 먼저 생성하세요. {BUILD_COMMAND}")
    source_stamps = []
    for path in source_files():
        stat = path.stat()
        source_stamps.append((path, stat.st_mtime_ns, stat.st_size))
    collection, sources, exact_matches = _load_index(CORPUS.stat().st_mtime_ns, tuple(source_stamps))
    client = _qdrant_client()
    published = collection_aliases(client)
    indexes = [(collection, sources, exact_matches)]
    indexes.extend(_published_index(client, published[name]) for name in LITERATURE_ALIASES if name in published)
    evidence = {}
    vectors = _encode([query.strip() for _, query, _ in queries], "query: ")
    for (key, _, exact_text), vector in zip(queries, vectors, strict=True):
        evidence[key] = []
        for collection, sources, matches in indexes:
            evidence[key].extend(_rank_passages(collection, sources, matches.get(exact_text, []), exact_text, vector))
    return evidence


def retrieve_evidence(causes):
    """채택된 원인과 검증 근거로 원문 구절을 검색한다."""
    queries = []
    for cause_id, cause in causes.items():
        query = " ".join(str(cause[key]) for key in ("근본원인 후보", "검증 근거", "채택 가설") if cause.get(key))
        queries.append((cause_id, query, cause["근본원인 후보"].strip()))
    return _retrieve_queries(queries)


def retrieve_effectiveness_evidence(actions):
    """승인된 조치마다 효과를 확인할 기록과 관찰 기준을 같은 KGMP·SOP 색인에서 찾는다."""
    return _retrieve_queries(
        (key, f"{action} 조치 후 효과 확인에 필요한 관찰 항목, 점검 기록 및 판정 기준", action.strip())
        for key, action in actions.items()
    )
