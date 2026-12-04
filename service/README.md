# 네프티파이 대시보드

학습한 LightGBM으로 Flow CSV를 재생하고 공격 유형과 의심 구간을 확인하는 Streamlit 대시보드입니다. 화면 구성과 입력·판정 규칙은 [구현 기능 명세](FUNC_SPEC_IMPLEMENTED.md)에 정리했습니다.

## 파일 준비

1. 팀 Drive의 `05. 모델링 저장/runs/20261202-0724_현우_lgbm_raw`에서 `model.joblib`, `preprocess.json`, `run_info.json`을 내려받아 `service/artifacts/`에 넣습니다. 시연 모델은 `split_v2`와 `raw` 전처리를 사용합니다.
2. [팀 Drive의 서비스 시연 자료](https://drive.google.com/drive/folders/1TnsiJbrdyjbc48231EznPAZ_RVhZOvg-)에서 `split_v2_test_replay_sample.csv`를 내려받아 `service/`에 둡니다. 사이드바에서 **테스트 샘플 불러오기**를 누르면 공식 `split_v2`의 테스트 행 중 유형별 20건씩 총 100건을 불러옵니다.
3. 운영 상황 시연은 같은 폴더의 `nefty_shopping_mall_scenario.csv`를 **Flow CSV**로 선택한 뒤 **업로드한 CSV 불러오기**를 누릅니다. 화면 설계와 서비스 아키텍처 그림도 같은 폴더에서 볼 수 있습니다.

서비스 ZIP을 받았다면 새 빈 폴더에 풉니다. 압축을 푼 폴더의 루트에는 `service/`와 `src/`가 나란히 있어야 합니다. 그 위치에서 아래 실행 명령을 시작합니다.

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

- 입력은 학습 특성 69개를 담은 UTF-8 CSV입니다. `replay_order`가 없으면 파일 순서대로 재생합니다. 수집 시각, 실제 유형, `src_ip`, `dst_ip`, `target_server`는 선택 정보이며 추론에서는 특성 69개만 사용합니다.
- **자동 재생**, **다음 Flow**, **전체 분석**으로 분석합니다. 상단에서 위험 상태별 건수와 유형별 예측 건수를 보고, 최근 공격 의심 흐름에서 개별 Flow 상세를 확인합니다.
- 개별 공격 의심 기준은 기본 70%입니다. 기본 구간 요약은 10건이 찬 구간의 의심 비율이 60% 이상인 상태가 연속 3번이면 **의심 집중**으로 표시합니다. **구간 판단 설정**에서 세 값을 바꿀 수 있습니다. 구간이 이어진 횟수는 재생 순번 기준입니다.
- **처리 성능**에서 CSV 읽기·검증 시간, 모델 추론 시간, 분석 처리량을 확인합니다. 처리량은 입력 변환부터 추론과 결과 구성까지 걸린 시간으로 계산합니다. 자동 재생 간격과 화면 표시 시간은 측정 범위 밖입니다.
- 실제 라벨이 있으면 유형별 재현율을 확인할 수 있습니다. 라벨이 없는 파일은 예측 건수를 표시합니다. **분석 이력 CSV 다운로드**로 필요할 때 결과를 저장합니다.

쇼핑몰 시나리오는 공개 Flow 데이터의 재생 순서를 구성한 시연 파일입니다. 현재 범위는 CSV 재생과 접속 중 이력 조회이며, 실시간 수집과 영구 이력 보관은 운영 확장에 해당합니다.

## 일괄 처리 시간 다시 측정

모델 세 파일과 기본 테스트 샘플을 준비한 뒤 `service/`에서 실행합니다. 공식 테스트 샘플을 반복한 100건·1,000건·10,000건 입력을 크기별로 9회 처리하고 중앙값을 JSON으로 출력합니다.

**Windows PowerShell**

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath ..\src).Path
.\.venv\Scripts\python.exe benchmark.py
```

**macOS/Linux**

```sh
PYTHONPATH="$PWD/../src" .venv/bin/python benchmark.py
```

측정 범위는 CSV 읽기·검증, 모델 추론, 위험 판정, 결과 집계입니다. 업로드와 브라우저 표시 시간은 발표 PC에서 별도로 확인합니다.
