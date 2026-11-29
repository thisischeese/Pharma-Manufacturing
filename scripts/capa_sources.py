"""CAPA 문서의 출처를 보존하고 채택 원인별로 관련 구절을 검색합니다."""

import hashlib
import json
import re
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KGMP = ROOT / "data/KGMP/의약품 제조 및 품질관리에 관한 규정(식품의약품안전처고시)(제2024-87호)(20241230).pdf"
CORPUS = ROOT / ".cache/capa-kordoc-v3.json"
BUILD_COMMAND = "uv run --link-mode copy --script scripts/build_kordoc_corpus.py --iterations 1"


def source_files():
    sops = sorted((ROOT / "data/synthetic/sop").glob("*.md"))
    if not sops:
        raise FileNotFoundError("data/synthetic/sop에서 SOP 원문을 찾을 수 없습니다.")
    return [KGMP, *sops]


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def search_passages(chunks):
    """절 이름은 본문의 검색 문맥으로 넘기고 문장 ID는 원래 값을 유지한다."""
    for _, section in groupby(chunks, key=lambda c: (c["source"], c["scope"])):
        title = previous_heading = ""
        for chunk in section:
            heading, text = chunk["heading"], chunk["text"]
            if heading and heading != previous_heading:
                title = ""
            previous_heading = heading
            if chunk["kind"] == "KGMP":
                # '1) ...' 목록 항목과 요구사항을 포함하는 헤딩도 인용할 수 있다.
                numbered = re.fullmatch(r"\d+(?:\.\d+)*\.?\s+(.+)", text)
                label = numbered[1] if numbered else text
                common_title = label in {"범위", "적용범위", "적용 범위", "목적", "원칙", "개요", "용어", "일반사항", "일반 사항"}
                appendix_title = chunk["scope"].partition("] ")[2]
                # 고시의 절 번호와 파서의 헤딩 표시가 일치해도, 지시·조건·수치가 담기면 인용 후보로 둔다.
                nominal_heading = numbered and heading == text and not re.search(
                    r"[.!?]$|(?:다|세요| 것|필수|금지|엄수|요망|해야 함|하여야 함)$|"
                    r"경우|이상|이하|초과|미만|매일|매주|마다|\d+\s*(?:회|분|시간|일|개월)", label
                )
                if common_title or nominal_heading or text == appendix_title:
                    title = text
                    continue
            yield dict(chunk, heading=title) if title and title != heading else chunk


@lru_cache(maxsize=1)
def _load_index(corpus_stamp, source_stamps):
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    if corpus["sources"] != fingerprints(source_files()):
        raise ValueError(f"원문이 변경되었습니다. 검색 자료를 갱신하세요. {BUILD_COMMAND}")
    # 앞쪽이 문장 중간에 끝나고 다음 쪽이 새 항목으로 시작하지 않으면 양쪽 원문을 확인한다.
    for left, right in pairwise(corpus["chunks"]):
        if (left["kind"] == right["kind"] == "KGMP" and left["location"] != right["location"]
                and not left["text"].endswith((".", "!", "?"))
                and not re.match(r"^(?:[가-하]|\d+)[.)]\s|^[①-⑳]", right["text"])):
            warning = f"쪽 경계 원문 확인 필요 ({left['location']} · {right['location']})"
            for chunk in (left, right):
                chunk["warning"] = chunk["warning"] or warning
    chunks = list(search_passages(corpus["chunks"]))
    # 한글 복합어와 조사 변형을 부분 일치시킨다.
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
    matrix = vectorizer.fit_transform([
        c["text"] if c["text"] == c["heading"] else f"{c['heading']} {c['text']}" for c in chunks
    ])
    scopes = vectorizer.transform([c["scope"] + " " + c["heading"] for c in chunks])
    # 두 고정 검색어의 유사도는 원문 색인이 바뀔 때만 다시 계산한다.
    fixed_queries = ["일탈 근본원인 조사 시정조치 예방조치 CAPA", "공정변수 설정 값 운전 범위"]
    capa_scores, parameter_scores = (matrix @ vectorizer.transform(fixed_queries).T).toarray().T
    return chunks, vectorizer, matrix, scopes, capa_scores, parameter_scores


def retrieve_evidence(causes, report=None):
    if not CORPUS.is_file():
        raise FileNotFoundError(f"KGMP·SOP 검색 자료를 먼저 생성하세요. {BUILD_COMMAND}")
    paths = source_files()
    source_stamps = []
    for path in paths:
        stat = path.stat()
        source_stamps.append((path.name, stat.st_mtime_ns, stat.st_size))
    chunks, vectorizer, matrix, scopes, capa_scores, parameter_scores = _load_index(
        CORPUS.stat().st_mtime_ns, tuple(source_stamps)
    )
    report = report or {}
    process = str(report.get("process") or "")
    equipment = str(report.get("equipment") or "").split("(")[0].strip()
    context = f"{process} {equipment}".strip()
    # 타정 RCA에서는 완제의약품 제조와 공통 설비 적격성평가 별표를 우선 검토한다.
    # 해당 범위 밖의 구절도 원인과 관련되면 후보로 남는다.
    tablet = "타정" in context
    scope_scores = (scopes @ vectorizer.transform([context]).T).toarray().ravel()
    weights = []
    scope_labels = []
    for chunk, similarity in zip(chunks, scope_scores):
        scope = chunk["scope"]
        weight = 1 + min(float(similarity), 1)
        matched = any(term and term in scope for term in (process, equipment))
        if tablet and chunk["kind"] == "KGMP":
            common = scope.startswith(("[별표 17]", "[별표 13]"))
            weight *= 2 if common else (0.55 if scope else 1)
            matched = matched or common
        products = re.search(r"제품\s*(\d+(?:·\d+)*)", scope)
        if report.get("code") is not None and products and str(report["code"]) not in products[1].split("·"):
            weight *= 0.4
            matched = False
        weights.append(weight)
        scope_labels.append("공정 관련 후보" if matched else "적용 범위 확인 필요")
    evidence = {}
    for cause_id, cause in causes.items():
        cause_text = cause["근본원인 후보"]
        evidence_text = " ".join(str(cause.get(key) or "") for key in ("근본원인 후보", "검증 근거", "채택 가설"))
        queries = vectorizer.transform([cause_text, evidence_text])
        cause_scores, evidence_scores = (matrix @ queries.T).toarray().T
        # 배치 통계나 반복된 검증 문구가 원인 자체보다 큰 비중을 차지하지 않도록 한다.
        relevance = (0.65 * cause_scores + 0.35 * evidence_scores) * weights
        hits = []
        for kind in ("KGMP", "합성 SOP"):
            ranking = relevance
            if kind == "KGMP" and re.search(r"설정\s*값|레시피|공정\s*조건", cause_text):
                ranking = relevance + parameter_scores * weights
            candidates = [i for i, c in enumerate(chunks) if c["kind"] == kind and ranking[i] > 0]
            ranked = sorted(candidates, key=ranking.__getitem__, reverse=True)[:3]
            if kind == "KGMP" and candidates:
                ranked.append(max(candidates, key=lambda i: relevance[i] + capa_scores[i] * weights[i]))
            for i in dict.fromkeys(ranked):
                hit = dict(chunks[i], applicability=scope_labels[i])
                if hit["warning"]:
                    hit["text"] = hit["warning"]
                hits.append(hit)
        evidence[cause_id] = hits
    return evidence
