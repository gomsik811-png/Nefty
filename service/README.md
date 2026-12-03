# 네프티파이 대시보드

학습한 LightGBM 모델로 Flow CSV를 재생하고 각 행을 정상, DDoS, DoS, 정찰·스캔, Mirai로 분류하는 Streamlit 시연 화면입니다. 이 브랜치는 대시보드 코드와 실행 환경을 관리합니다.

## 파일 준비

1. 팀 Drive의 `05. 모델링 저장/runs/20261202-0724_현우_lgbm_raw`에서 `model.joblib`, `preprocess.json`, `run_info.json`을 내려받아 `service/artifacts/`에 넣습니다. 이 모델은 `split_v2`의 `raw` 전처리를 사용합니다.
2. 팀 Drive의 `01. 기획 파일 / 주제 / 문제 / 과제 / 결과 / WBS` 아래 `네프티파이 서비스 시연 자료 - 김명현`에서 `valid_replay_sample.csv`를 내려받아 `service/`에 두면 **검증 샘플 불러오기**로 재생할 수 있습니다.
3. 같은 폴더의 `nefty_shopping_mall_scenario.csv`는 대시보드의 **Flow CSV**로 선택한 뒤 **업로드한 CSV 불러오기**를 누릅니다. 화면 설계와 서비스 아키텍처 PNG도 시연 자료 폴더에서 볼 수 있습니다.

CSV와 모델은 Drive에서 관리합니다. `model.joblib`은 팀 학습 결과 폴더에서 받으세요.

## 로컬 실행

저장소 루트에서 `service/`로 이동해서 실행합니다. `PYTHONPATH`에 공용 `src/`를 추가하면 `inference.py`가 학습 파이프라인과 같은 `dataset.transform`을 불러옵니다.

**Windows PowerShell**

```powershell
Set-Location service
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path -LiteralPath ..\src).Path
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8514
```

**macOS/Linux**

```sh
cd service
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH="$PWD/../src" .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8514
```

브라우저에서 [로컬 대시보드](http://127.0.0.1:8514/)를 엽니다. 같은 포트를 사용 중이면 실행 명령의 `8514`를 비어 있는 포트로 바꿉니다.

## CSV 재생과 결과 확인

- 입력은 모델 학습에 사용한 69개 Flow 특성을 담은 UTF-8 CSV입니다. `replay_order`가 없으면 파일 순서대로 재생합니다. 수집 시각과 실제 유형은 선택 정보이며 모델 입력에 포함되지 않습니다.
- **자동 재생**, **다음 Flow**, **전체 분석** 중 원하는 방식으로 예측을 시작합니다. 기본 그래프는 최근 최대 10건 중 공격 의심 비율을 표시합니다. 유형별 건수와 개별 공격 점수도 볼 수 있습니다.
- 공격 점수는 `1 − 정상 점수`입니다. 공격 의심 기준은 기본 70%이며, 40% 이상이면서 기준 미만이면 주의로 표시합니다. 기준 변경은 위험 판정에 적용됩니다.
- 실제 라벨이 있는 경우 분석 기록에서 유형별 재현율을 확인할 수 있습니다. **분석 이력 CSV 다운로드**로 재생 결과를 저장합니다.

대시보드에 표시하는 결과는 선택한 CSV의 추론 결과입니다. 시연 CSV의 재생 순서는 실제 수집 순서를 의미하지 않습니다.
