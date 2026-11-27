# /// script
# requires-python = ">=3.12"
# dependencies = ["kordoc==0.2.1"]
# ///
"""kordoc 문서 파싱을 검증하고 반복 호출 시간을 측정합니다."""

import argparse
from math import ceil
from pathlib import Path
from platform import machine, python_version, system
from shutil import which
from statistics import median
from subprocess import CalledProcessError, run
from tempfile import TemporaryDirectory
from time import perf_counter

from kordoc import KordocClient, KordocConfig, KordocError, ParseResult


DEFAULT_ITERATIONS = 50
WARMUP_RUNS = 5
ENGINE_CLI = Path(__file__).resolve().parents[1] / "node_modules/kordoc/dist/cli.js"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", help="문서 경로 (기본값은 내장 HWPX 샘플)")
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
        run(
            [node, ENGINE_CLI, "generate", "-", "--plain", "--silent", "-o", sample_path],
            input=SAMPLE_MARKDOWN,
            encoding="utf-8",
            check=True,
        )
        benchmark(sample_path, args.iterations, config, sample=True)


if __name__ == "__main__":
    try:
        main()
    except (KordocError, OSError, CalledProcessError, ValueError) as error:
        raise SystemExit(f"kordoc 테스트 실패 · {error}") from None
