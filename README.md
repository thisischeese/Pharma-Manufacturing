# Pharma-Manufacturing
Lek

## 노트북

| 노트북 | 내용 |
|---|---|
| `notebooks/EDA_Lek_yield.ipynb` | 수율 저하 시나리오 탐색 (EDA) |
| `notebooks/RCA_Lek_yield_deviation.ipynb` | 수율 일탈 근본원인분석(RCA) — 제품 23 · 배치 790: 일탈 규격 → 5W1H → 일탈 발생보고서 → 6M → 5 Why → 통계 검정 → RCA 보고서 |
| [RCA 원인별 CAPA 검토](notebooks/CAPA.ipynb) | Qdrant에서 고시·안내서와 합성 SOP를 검색해 CA·PA 초안 및 승인된 조치의 유효성 평가 근거를 조회 |

## uv 가상환경으로 노트북 실행

저장소 루트에서 다음 명령을 실행하면 `uv.lock`에 맞춰 Python 3.12 환경을 `.venv`에 준비하고, 같은 환경에서 JupyterLab을 엽니다.

```bash
uv sync --locked --python 3.12
uv run --locked jupyter lab
```

JupyterLab에서 노트북을 열고 **Python 3 (ipykernel)** 커널을 사용합니다. VS Code에서 직접 열 경우 **Select Kernel → Python Environments**에서 이 저장소의 `.venv`를 선택합니다. [VS Code 커널 선택](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management#python-environments)

새 Python 패키지는 저장소 루트에서 `uv add <패키지>`로 추가해 `pyproject.toml`과 `uv.lock`에 기록합니다.

CAPA 노트북의 ‘RCA 입력’ 셀에 원인 판정 자료를 넣고 위에서부터 실행합니다. CA·PA 초안을 승인하면 조치별 유효성 평가 예시를 검토할 수 있습니다. [RCA 원인별 CAPA 검토](notebooks/CAPA.ipynb)

### CAPA LangSmith 추적

[`.env.example`](.env.example)의 LangSmith 항목을 저장소 루트의 `.env`에 추가합니다. 추적은 `LANGSMITH_TRACING=false`가 기본값이고, 입력·출력 본문은 숨김으로 설정되어 있습니다. [입력·출력 숨김 설정](https://docs.langchain.com/langsmith/mask-inputs-outputs)

1. LangSmith에서 **Connect an existing agent**를 선택하고 `.env`의 `LANGSMITH_AGENT_ID`와 같은 ID로 에이전트를 등록합니다. 예시 ID는 `pharma-manufacturing-capa`입니다. [에이전트 등록](https://docs.langchain.com/langsmith/create-an-agent)
2. 대상 워크스페이스의 키를 `.env`의 `LANGSMITH_API_KEY`에 넣고 `LANGSMITH_TRACING=true`로 바꿉니다. 여러 워크스페이스에 접근할 수 있는 키라면 `LANGSMITH_WORKSPACE_ID`를, 기본 리전 외의 워크스페이스라면 `LANGSMITH_ENDPOINT`를 지정합니다. [키 발급](https://docs.langchain.com/langsmith/create-account-api-key) · [리전 설정](https://docs.langchain.com/langsmith/trace-with-langgraph)
3. CAPA 노트북에서 **모두 실행**을 누릅니다. 첫 셀은 `.env`의 LangSmith 설정을 다시 읽습니다. 등록한 에이전트의 **Tracing → Local**에서 새 실행을 확인합니다. [추적 확인](https://docs.langchain.com/langsmith/log-traces-to-agent#send-your-first-trace)

## Kordoc 검색 자료 생성과 테스트

`notebooks/CAPA.ipynb`의 근거 검색은 프로젝트 `.env`의 `QDRANT_URL`과 `QDRANT_API_KEY`를 사용합니다. 첫 검색에서 고시·안내서와 합성 SOP의 구절, 출처, 임베딩을 Qdrant에 저장합니다. 최초 적재에는 컬렉션과 색인을 생성하고 포인트를 쓸 수 있는 키가 필요합니다. 같은 자료는 다음 실행에서 기존 컬렉션을 조회합니다. 원문을 갱신하고 검색 자료를 다시 빌드하면 변경된 구절에 맞춰 새 컬렉션을 사용합니다.

Node.js 20 이상과 npm이 설치된 환경에서 저장소 루트의 터미널로 실행합니다. 빌드 스크립트는 kordoc 엔진 4.22.0이 필요할 때 npm으로 자동 설치합니다. 이미지 페이지에서 인용할 본문이 추출되지 않으면 한국어 OCR을 실행하며, 첫 사용 시 모델을 내려받습니다.

```bash
uv run --link-mode copy --script scripts/build_kordoc_corpus.py
uv run --locked python -m unittest discover -s scripts -v
```

빌드 명령은 검색 자료가 없거나 원문이 바뀌었을 때 실행합니다. 기본 빌드는 HWPX 샘플을 한 번 검증한 뒤 KGMP PDF와 합성 SOP Markdown에서 검색 자료를 생성합니다. 샘플의 파싱 성능도 측정하려면 빌드 명령에 `--iterations 50`을 추가합니다.
