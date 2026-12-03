"""참고문헌의 PDF·XML을 Qdrant에 적재하고 실제 저장된 PMID를 확인한다."""

import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import pypdf

import capa_sources as sources

ROOT = sources.ROOT
REFERENCES = ROOT / "notebooks/rca_batches/campaign164_references.md"


def literature_chunks(markdown):
    section = ""
    chunks = []
    seen = set()
    for line_number, raw in enumerate(markdown.splitlines(), 1):
        line = raw.strip()
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not re.match(r"^\d+\s*[.)]", line) and "[PubMed" not in line:
            continue
        match = re.fullmatch(
            r"\d+\s*[.)]\s*\*\*(.+?)\*\*\s+(.+?)\s+\[PubMed (\d+)\]\((https://pubmed\.ncbi\.nlm\.nih\.gov/\3/)\)", line
        )
        if not match or not all(value.strip() for value in match.groups()):
            raise ValueError(f"{REFERENCES.name}:{line_number} 참고문헌 제목, 요약, PMID와 링크를 확인하세요.")
        title, summary, pmid, url = match.groups()
        if pmid in seen:
            raise ValueError(f"{REFERENCES.name}:{line_number} 참고문헌 PMID가 중복되었습니다. {pmid}")
        seen.add(pmid)
        chunks.append({
            "id": f"PMID-{pmid}", "kind": "논문 요약", "source": REFERENCES.relative_to(ROOT).as_posix(),
            "location": url, "heading": title.strip(), "scope": section, "text": summary.strip(),
            "pmid": pmid, "warning": "",
        })
    if not chunks:
        raise ValueError("캠페인 참고문헌에서 논문을 찾을 수 없습니다.")
    return chunks


def passages(path, contents):
    if path.suffix == ".pdf":
        for page_number, page in enumerate(pypdf.PdfReader(BytesIO(contents)).pages, 1):
            yield f"PDF {page_number}쪽", page.extract_text()
        return

    article = ElementTree.fromstring(contents)
    pmid = article.findtext(".//article-meta/article-id[@pub-id-type='pmid']")
    body = article.find("body")
    if pmid != path.stem or body is None:
        raise ValueError(f"{path.name}의 PMID와 본문을 확인하세요.")
    for section in body.findall("sec"):
        title = "".join(section.find("title").itertext())
        for paragraph in section.iter("p"):
            yield title, "".join(paragraph.itertext())


def cached_passages(path):
    contents = path.read_bytes()
    # 추출·분할 규칙이 변경되면 버전도 올린다.
    version = f"v1-{pypdf.__version__}-{path.name}".encode()
    digest = hashlib.sha256(version + b"\0" + contents).hexdigest()
    cache = ROOT / ".cache/literature-passages" / (digest + ".json")
    try:
        rows = json.loads(cache.read_bytes())
        if isinstance(rows, list) and rows and all(
            isinstance(row, list) and len(row) == 2 and all(isinstance(x, str) for x in row) for row in rows
        ):
            return rows
    except (OSError, ValueError):
        pass

    rows = []
    for location, text in passages(path, contents):
        words = text.split()
        for start in range(0, len(words), 140):
            rows.append([location, " ".join(words[start:start + 140])])
    if not rows:
        raise ValueError(f"{path.name}에서 본문을 읽을 수 없습니다.")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as directory:
            tmp = Path(directory) / cache.name
            tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cache)
    except OSError:
        pass  # 읽기 전용 환경에서도 현재 적재에는 추출한 구절을 사용한다.
    return rows


def fulltext_chunks(paths, references):
    by_pmid = {record["pmid"]: record for record in references}
    for path in paths:
        record = by_pmid[path.stem]
        for number, (location, text) in enumerate(cached_passages(path), 1):
            yield dict(record, id=f"PMID-{path.stem}-p{number}", kind="논문 본문",
                       source=f"data/literature/{path.name}", scope=record["heading"],
                       heading=location, location=location, url=record["location"], text=text)


def fulltext_files(references):
    for record in references:
        for extension in (".xml", ".pdf"):
            path = ROOT / "data/literature" / (record["pmid"] + extension)
            if path.is_file():
                yield path
                break


def main():
    references = literature_chunks(REFERENCES.read_text(encoding="utf-8"))
    expected = {paper["pmid"] for paper in references}
    files = list(fulltext_files(references))
    summaries = sources._index_collection(references, prefix="capa_literature_")
    client = sources._qdrant_client()
    chunks = list(fulltext_chunks(files, references))
    collection = sources._index_collection(chunks, prefix="capa_fulltext_") if chunks else None
    stored = set()
    if collection:
        stored.update(point.payload["pmid"] for point in sources.collection_points(client, collection, ["pmid"]))

    if stored != {path.stem for path in files}:
        raise SystemExit(f"적재 검증 실패 · 원본 파일과 Qdrant의 PMID가 다릅니다. {collection}")
    sources.publish_aliases(client, dict(zip(sources.LITERATURE_ALIASES, (summaries, collection), strict=True)))
    print("본문 컬렉션:", sources.LITERATURE_ALIASES[1] if collection else "없음")
    print(f"전문 적재: {len(stored)} / {len(expected)}편")
    print("누락 PMID:", ", ".join(sorted(expected - stored)) or "없음")


if __name__ == "__main__":
    main()
