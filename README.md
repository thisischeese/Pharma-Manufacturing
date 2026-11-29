# Pharma-Manufacturing
Lek

## 노트북

| 노트북 | 내용 |
|---|---|
| `notebooks/EDA_Lek_yield.ipynb` | 수율 저하 시나리오 탐색 (EDA) |
| `notebooks/RCA_Lek_yield_deviation.ipynb` | 수율 일탈 근본원인분석(RCA) — 제품 23 · 배치 790: 일탈 규격 → 5W1H → 일탈 발생보고서 → 6M → 5 Why → 통계 검정 → RCA 보고서 |
| [제품·배치별 OpenAI CAPA 노트북](notebooks/capa_workflow_guide.ipynb) | 에이전트가 CA·PA 초안과 근거 검토 의견을 작성하고, 코드가 필수 입력·수치 기준과 승인·종결 확인 기록을 처리 |

## uv 가상환경으로 노트북 실행

저장소 루트에서 다음 명령을 실행하면 `uv.lock`에 맞춰 Python 3.12 환경을 `.venv`에 준비하고, 같은 환경에서 JupyterLab을 엽니다.

```bash
uv sync --locked --python 3.12
uv run --locked jupyter lab
```

JupyterLab에서 노트북을 열고 **Python 3 (ipykernel)** 커널을 사용합니다. VS Code에서 직접 열 경우 **Select Kernel → Python Environments**에서 이 저장소의 `.venv`를 선택합니다. [VS Code 커널 선택](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management#python-environments)

새 Python 패키지는 저장소 루트에서 `uv add <패키지>`로 추가해 `pyproject.toml`과 `uv.lock`에 기록합니다.

CAPA 노트북은 첫 셀에 실행 환경을 표시하고 저장소 루트의 `.env`에서 API 설정을 읽습니다. [CAPA 실행 가이드](notebooks/capa_workflow_guide.ipynb)

5.4에서 승인 권고 조치를 선택하고 확인자명만 입력해 **승인**을 기록할 수 있습니다. 전체 실행은 5.4에서 조치별 결정을 기다리고, 모든 조치의 **승인** 또는 **해당 없음**이 저장되면 6.1의 이행 현황 셀을 이어서 실행합니다. 보완이 필요하면 **보완 요청**을 기록하고 **실행 중단**을 눌러 해당 입력을 수정합니다. 이행 기록과 전후 관찰자료를 입력하면 7.4에서 유효성을 평가할 수 있습니다. 보고서를 확인한 뒤 **종결 승인**을 누르면 종결이 확정됩니다.

원인별 CA·PA 초안은 한 요청으로 생성합니다. 에이전트는 요청당 OpenAI 모델을 최대 두 번 호출하며, 근거 조회를 요청하는 호출도 횟수에 포함됩니다. 한도 안에 유효한 응답을 얻지 못하면 해당 요청을 실패로 처리합니다.

결정 이력은 `.cache/capa_review_history.sqlite3`에 저장됩니다. 진행 중인 계획·이행·평가 상태는 노트북 커널에 유지됩니다.

### CAPA LangSmith 추적

[`.env.example`](.env.example)의 LangSmith 항목을 저장소 루트의 `.env`에 추가합니다. 추적은 `LANGSMITH_TRACING=false`가 기본값이고, 입력·출력 본문은 숨김으로 설정되어 있습니다. [입력·출력 숨김 설정](https://docs.langchain.com/langsmith/mask-inputs-outputs)

1. LangSmith에서 **Connect an existing agent**를 선택하고 `.env`의 `LANGSMITH_AGENT_ID`와 같은 ID로 에이전트를 등록합니다. 예시 ID는 `pharma-manufacturing-capa`입니다. [에이전트 등록](https://docs.langchain.com/langsmith/create-an-agent)
2. 대상 워크스페이스의 키를 `.env`의 `LANGSMITH_API_KEY`에 넣고 `LANGSMITH_TRACING=true`로 바꿉니다. 여러 워크스페이스에 접근할 수 있는 키라면 `LANGSMITH_WORKSPACE_ID`를, 기본 리전 외의 워크스페이스라면 `LANGSMITH_ENDPOINT`를 지정합니다. [키 발급](https://docs.langchain.com/langsmith/create-account-api-key) · [리전 설정](https://docs.langchain.com/langsmith/trace-with-langgraph)
3. CAPA 노트북에서 **모두 실행**을 누릅니다. 첫 셀은 `.env`의 LangSmith 설정을 다시 읽습니다. 등록한 에이전트의 **Tracing → Local**에서 새 실행을 확인합니다. [추적 확인](https://docs.langchain.com/langsmith/log-traces-to-agent#send-your-first-trace)

추적을 켜고 같은 배치를 다시 실행하면 4.1에서 채택 원인의 CA·PA 초안을 요청해 새 트레이스를 기록합니다. 노트북에는 진행 중인 초안·계획·승인 상태가 유지됩니다.

## Kordoc 검색 자료 생성과 테스트

Node.js 20 이상에서 저장소 루트의 터미널로 실행합니다.

```bash
npm install --no-save --no-package-lock kordoc@4.22.0
uv run --link-mode copy --script scripts/build_kordoc_corpus.py --iterations 1
uv run --locked python -m unittest discover -s scripts -v
```
