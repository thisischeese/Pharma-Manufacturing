# /// script
# requires-python = ">=3.12"
# dependencies = ["kordoc==0.2.1", "pypdf==7.1.1"]
# ///
"""kordoc 파싱을 검증하고 기본 실행에서는 CAPA용 KGMP·SOP 검색 자료를 생성합니다."""

import argparse
import hashlib
import json
import re
import unicodedata
from io import BytesIO
from math import ceil
from pathlib import Path
from platform import machine, python_version, system
from shutil import which
from statistics import median
from subprocess import CalledProcessError, run
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from kordoc import KordocClient, KordocConfig, KordocError, ParseResult
from pypdf import PdfReader, PdfWriter
from capa_passages import pdf_passages, sentences
from capa_sources import CORPUS, ROOT, fingerprints, source_files


DEFAULT_ITERATIONS = 50
WARMUP_RUNS = 5
ENGINE_VERSION = "4.22.0"
ENGINE_CLI = ROOT / "node_modules/kordoc/dist/cli.js"
SAMPLE_TITLE = "kordoc 변환 테스트"
SAMPLE_BODY = "한글 본문이 정상적으로 추출됩니다."
SAMPLE_TABLE_ROW = "| 파싱 | 성공 |"
SAMPLE_MARKDOWN = f"""# {SAMPLE_TITLE}

{SAMPLE_BODY}

| 항목 | 결과 |
| --- | --- |
{SAMPLE_TABLE_ROW}"""


def measure_parse(client: KordocClient, path: Path) -> tuple[ParseResult, float]:
    start = perf_counter()
    result = client.parse(path, ocr=False)
    elapsed_ms = (perf_counter() - start) * 1_000
    result.raise_for_error()
    return result, elapsed_ms


def validate_sample(result: ParseResult) -> None:
    markdown = result.markdown or ""
    checks = [
        ("HWPX 형식", result.file_type == "hwpx"),
        ("한글 제목", markdown.startswith(f"# {SAMPLE_TITLE}\n")),
        ("한글 본문", SAMPLE_BODY in markdown),
        ("표의 셀 값", SAMPLE_TABLE_ROW in markdown),
        ("표 블록", any(block["type"] == "table" for block in result.blocks)),
    ]
    missing = [label for label, passed in checks if not passed]
    if missing:
        raise ValueError(f"HWPX 샘플 검증 실패 · {', '.join(missing)}")


def benchmark(
    client: KordocClient, path: Path, iterations: int, *, sample: bool = False
) -> None:
    input_bytes = path.stat().st_size
    engine_version = client.worker_info()[0]["version"]
    result, first_ms = measure_parse(client, path)
    if sample:
        validate_sample(result)

    for _ in range(WARMUP_RUNS):
        measure_parse(client, path)
    times = sorted(measure_parse(client, path)[1] for _ in range(iterations))

    total_ms = sum(times)
    p95_ms = times[ceil(iterations * 0.95) - 1]
    name = "내장 HWPX 샘플" if sample else str(path)
    markdown_bytes = len((result.markdown or "").encode("utf-8"))

    print(f"Python {python_version()} · {system()}/{machine()} · kordoc {engine_version}")
    print(f"입력 {name} · {result.file_type} · {input_bytes} B")
    print(f"검증 통과 · Markdown {markdown_bytes} B · 블록 {len(result.blocks)}개")
    if result.warnings:
        print(f"파싱 경고 {', '.join(warning['code'] for warning in result.warnings)}")

    print(f"첫 호출 1회 · 워밍업 {WARMUP_RUNS}회 · 본측정 {iterations}회 · OCR 끔")
    print(f"첫 호출 {first_ms:.2f} ms")
    print(f"평균 {total_ms / iterations:.2f} ms · 중앙값 {median(times):.2f} ms · P95 {p95_ms:.2f} ms")
    print(f"직렬 처리량 {iterations * 1_000 / total_ms:.1f} 문서/초")


PDF_DOCUMENTS = {
    "assign.pdf": ("MFDS-2026-74", "assign"),
    "manifacture.pdf": ("KGMP", "manifacture"),
    "11.+설계기반+품질고도화(QbD)+도입대비를+위한+품질심사+안내서1.pdf":
        ("MFDS-QBD", "민원인 안내서"),
    "ICH+Q8+,Q9+및+Q10+가이드라인+질의응답집.pdf":
        ("MFDS-ICH-Q8-Q9-Q10", "민원인 안내서"),
    "신약+규격설정+가이드라인(민원인안내서).pdf":
        ("MFDS-SPEC-2020", "민원인 안내서"),
    "의약품 제조 및 품질관리에 관한 규정(식품의약품안전처고시)(제2024-87호)(20241230).pdf":
        ("KGMP", "GMP 고시"),
    "의약품의 품목허가·신고·심사 규정(식품의약품안전처고시)(제2026-74호)(20261030).pdf":
        ("MFDS-2026-74", "허가·심사 고시"),
}


def kgmp_chunks(client: KordocClient, path: Path) -> tuple[list[dict], int]:
    source = path.relative_to(ROOT).as_posix()
    name = unicodedata.normalize("NFC", path.name)
    if name in PDF_DOCUMENTS:
        prefix, kind = PDF_DOCUMENTS[name]
    else:
        prefix = "PDF-" + hashlib.sha256(name.encode()).hexdigest()[:16]
        kind = "기타 PDF"
    pages = PdfReader(path).pages
    if not pages:
        raise ValueError("KGMP PDF에서 페이지별 본문을 추출하지 못했습니다.")
    chunks = []
    skipped_pages = []
    appendix = ""
    # 페이지를 먼저 나누어 인접한 쪽의 표·본문이 한 출처로 합쳐지지 않게 한다.
    for page_number, page in enumerate(pages, 1):
        location = f"PDF {page_number}쪽"
        writer = PdfWriter()
        writer.add_page(page)
        buffer = BytesIO()
        writer.write(buffer)
        parsed = client.parse_bytes(buffer.getvalue(), ocr=False, images=False, tables=True)
        parsed.raise_for_error()
        text = (parsed.markdown or "").strip()
        title = re.search(r"(?m)^[# ]*(\[별표 [\d의]+\])(?:\s*\n+\s*| +)[# ]*([^\n]+)", text)
        if title and len(re.findall(r"(?m)^[# ]*\[별표 ", text)) == 1:
            appendix = re.sub(r"</?u>", "", " ".join(title.groups()))
        passages = list(pdf_passages(parsed.blocks))
        if not passages:
            scanned = client.parse_bytes(buffer.getvalue(), ocr=True, images=False, tables=True)
            scanned.raise_for_error()
            passages = list(pdf_passages(scanned.blocks))
        if not passages:
            skipped_pages.append(str(page_number))
            continue
        for index, (passage, heading, warning) in enumerate(passages, 1):
            chunks.append({
                "id": f"{prefix}-p{page_number}-s{index}", "kind": kind,
                "source": source, "location": location, "heading": heading,
                "scope": appendix, "text": passage, "warning": warning,
            })
    if not chunks:
        raise ValueError(f"{path.name}에서 인용할 본문을 찾을 수 없습니다.")
    if skipped_pages:
        print(f"{name} · 인용할 본문이 없는 쪽 {', '.join(skipped_pages)}")
    return chunks, len(pages)


def sop_chunks(path: Path):
    markdown = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^## (.+)$", markdown)
    if len(sections) == 1:
        raise ValueError(f"{path.name}에서 SOP 절을 찾을 수 없습니다.")
    source = path.relative_to(ROOT).as_posix()
    scope = sections[0].strip()
    section_pairs = zip(sections[1::2], sections[2::2], strict=True)
    for number, (heading, body) in enumerate(section_pairs, 1):
        heading = heading.strip()
        for index, sentence in enumerate(sentences(body), 1):
            yield {
                "id": f"{path.stem}-{number}-s{index}", "kind": "합성 SOP",
                "source": source, "location": heading, "heading": heading,
                "scope": scope, "text": sentence, "warning": "",
            }


def build_corpus(client: KordocClient) -> None:
    paths = source_files()
    sources = fingerprints(paths)
    chunks = []
    page_count = sop_count = 0
    for path in paths:
        if path.suffix == ".pdf":
            passages, pages = kgmp_chunks(client, path)
            chunks.extend(passages)
            page_count += pages
        elif path.suffix == ".md":
            chunks.extend(sop_chunks(path))
            sop_count += 1
    if len({chunk["id"] for chunk in chunks}) != len(chunks):
        raise ValueError("코퍼스에 중복 인용 ID가 있습니다.")
    if sources != fingerprints(source_files()):
        raise ValueError("파싱 중에 원문이 변경되었습니다. 다시 실행하세요.")
    CORPUS.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=CORPUS.parent, delete=False) as target:
        json.dump({"sources": sources, "chunks": chunks}, target, ensure_ascii=False)
    Path(target.name).replace(CORPUS)
    print(f"CAPA 검색 자료 생성 · PDF {page_count}쪽 · "
          f"SOP {sop_count}개 · 구절 {len(chunks)}개 · {CORPUS.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", help="개별 측정 문서. 생략하면 샘플 검사 후 CAPA 검색 자료 생성")
    parser.add_argument(
        "--iterations", type=int,
        help=f"성능 측정을 실행할 횟수 (개별 문서 지정 시 기본 {DEFAULT_ITERATIONS}회)",
    )
    args = parser.parse_args()
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations에는 1 이상의 정수를 입력하세요.")

    node = which("node")
    if node is None:
        raise FileNotFoundError("Node.js 20 이상을 설치하세요.")
    manifest = ENGINE_CLI.parents[1] / "package.json"
    if not (ENGINE_CLI.is_file() and manifest.is_file()
            and json.loads(manifest.read_text(encoding="utf-8")).get("version") == ENGINE_VERSION):
        npm = which("npm")
        if npm is None:
            raise FileNotFoundError("kordoc 엔진을 설치하려면 npm이 필요합니다.")
        run([npm, "install", "--no-save", "--no-package-lock", f"kordoc@{ENGINE_VERSION}"],
            cwd=ROOT, check=True)
    config = KordocConfig(node=node, cli=ENGINE_CLI)

    with KordocClient(config) as client:
        if args.file is not None:
            benchmark(client, args.file, args.iterations or DEFAULT_ITERATIONS)
            return

        with TemporaryDirectory(prefix="kordoc-test-") as directory:
            sample_path = Path(directory) / "sample.hwpx"
            run(
                [node, ENGINE_CLI, "generate", "-", "--plain", "--silent", "-o", sample_path],
                input=SAMPLE_MARKDOWN, encoding="utf-8", check=True,
            )
            if args.iterations is None:
                sample = client.parse(sample_path, ocr=False)
                sample.raise_for_error()
                validate_sample(sample)
            else:
                benchmark(client, sample_path, args.iterations, sample=True)
        build_corpus(client)


if __name__ == "__main__":
    try:
        main()
    except (KordocError, OSError, CalledProcessError, ValueError) as error:
        raise SystemExit(f"kordoc 테스트 실패 · {error}") from None
