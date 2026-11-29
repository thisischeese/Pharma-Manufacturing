# /// script
# requires-python = ">=3.12"
# dependencies = ["kordoc==0.2.1", "pypdf==7.1.1"]
# ///
"""kordoc 파싱을 검증하고 기본 실행에서는 CAPA용 KGMP·SOP 검색 자료를 생성합니다."""

import argparse
import json
import re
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
from capa_sources import CORPUS, KGMP, ROOT, fingerprints, source_files


DEFAULT_ITERATIONS = 50
WARMUP_RUNS = 5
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
    path: Path, iterations: int, config: KordocConfig, *, sample: bool = False
) -> None:
    input_bytes = path.stat().st_size
    with KordocClient(config) as client:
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


def generate_hwpx(node, source: Path | str, output: Path, *, markdown: str | None = None) -> None:
    run(
        [node, ENGINE_CLI, "generate", source, "--plain", "--silent", "-o", output],
        input=markdown,
        encoding="utf-8",
        check=True,
    )


def build_corpus(config, node, temp_dir):
    paths = source_files()
    sources = fingerprints(paths)
    chunks = []
    with KordocClient(config) as client:
        appendix = ""
        # 페이지를 먼저 나누어 인접한 쪽의 표·본문이 한 출처로 합쳐지지 않게 한다.
        for page_number, page in enumerate(PdfReader(KGMP).pages, 1):
            writer = PdfWriter()
            writer.add_page(page)
            buffer = BytesIO()
            writer.write(buffer)
            parsed = client.parse_bytes(buffer.getvalue(), ocr=False, images=False, tables=True)
            parsed.raise_for_error()
            text = (parsed.markdown or "").strip()
            if not text:
                raise ValueError(f"KGMP PDF {page_number}쪽에서 본문을 추출하지 못했습니다.")
            title = re.search(r"(?m)^[# ]*(\[별표 [\d의]+\])(?:\s*\n+\s*| +)[# ]*([^\n]+)", text)
            if title and len(re.findall(r"(?m)^[# ]*\[별표 ", text)) == 1:
                appendix = re.sub(r"</?u>", "", " ".join(title.groups()))
            passages = list(pdf_passages(parsed.blocks))
            if not passages:
                raise ValueError(f"KGMP PDF {page_number}쪽에서 인용할 본문을 찾을 수 없습니다.")
            for index, (passage, heading, warning) in enumerate(passages, 1):
                chunks.append({"id": f"KGMP-p{page_number}-s{index}", "kind": "KGMP",
                               "source": KGMP.relative_to(ROOT).as_posix(), "location": f"PDF {page_number}쪽",
                               "heading": heading, "scope": appendix, "text": passage, "warning": warning})
        if not chunks:
            raise ValueError("KGMP PDF에서 페이지별 본문을 추출하지 못했습니다.")
        for path in paths[1:]:
            # 4.22.0은 Markdown을 generate의 입력으로 받는다.
            hwpx = temp_dir / (path.stem + ".hwpx")
            generate_hwpx(node, path, hwpx)
            sop = client.parse(hwpx, ocr=False)
            sop.raise_for_error()
            markdown = re.sub(r"\\([_*~])", r"\1", sop.markdown or "")
            if markdown.split() != path.read_text(encoding="utf-8").split():
                raise ValueError(f"{path.name}의 파싱 결과가 원문과 다릅니다.")
            sections = re.split(r"(?m)^## (.+)$", markdown)
            if len(sections) == 1:
                raise ValueError(f"{path.name}에서 SOP 절을 찾을 수 없습니다.")
            for number, (heading, body) in enumerate(zip(sections[1::2], sections[2::2]), 1):
                for index, sentence in enumerate(sentences(body), 1):
                    chunks.append({"id": f"{path.stem}-{number}-s{index}", "kind": "합성 SOP",
                                   "source": path.relative_to(ROOT).as_posix(), "location": heading.strip(),
                                   "heading": heading.strip(), "scope": sections[0].strip(),
                                   "text": sentence, "warning": ""})
    if sources != fingerprints(source_files()):
        raise ValueError("파싱 중에 원문이 변경되었습니다. 다시 실행하세요.")
    CORPUS.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=CORPUS.parent, delete=False) as target:
        json.dump({"sources": sources, "chunks": chunks}, target, ensure_ascii=False)
    Path(target.name).replace(CORPUS)
    print(f"CAPA 검색 자료 생성 · KGMP 본문 {len({c['location'] for c in chunks if c['kind'] == 'KGMP'})}쪽 · "
          f"SOP {len(paths) - 1}개 · 구절 {len(chunks)}개 · {CORPUS.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", help="개별 측정 문서. 생략하면 샘플 검사 후 CAPA 검색 자료 생성")
    parser.add_argument(
        "--iterations", type=int, default=DEFAULT_ITERATIONS,
        help="워밍업 이후 측정 횟수 (기본 %(default)s회)",
    )
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations에는 1 이상의 정수를 입력하세요.")

    node = which("node")
    if node is None:
        raise FileNotFoundError("Node.js 20 이상을 설치하세요.")
    if not ENGINE_CLI.is_file():
        raise FileNotFoundError(
            "저장소 루트에서 다음 명령으로 kordoc 엔진을 설치하세요. "
            "npm install --no-save --no-package-lock kordoc@4.22.0"
        )
    config = KordocConfig(node=node, cli=ENGINE_CLI)

    if args.file is not None:
        benchmark(args.file, args.iterations, config)
        return

    with TemporaryDirectory(prefix="kordoc-test-") as directory:
        sample_path = Path(directory) / "sample.hwpx"
        generate_hwpx(node, "-", sample_path, markdown=SAMPLE_MARKDOWN)
        benchmark(sample_path, args.iterations, config, sample=True)
        build_corpus(config, node, Path(directory))


if __name__ == "__main__":
    try:
        main()
    except (KordocError, OSError, CalledProcessError, ValueError) as error:
        raise SystemExit(f"kordoc 테스트 실패 · {error}") from None
