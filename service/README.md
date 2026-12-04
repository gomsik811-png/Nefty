# 네프티파이 대시보드

학습한 LightGBM으로 Flow CSV를 재생하고 공격 유형과 의심 구간을 확인하는 Streamlit 대시보드입니다. 화면 구성과 입력·판정 규칙은 [구현 기능 명세](FUNC_SPEC_IMPLEMENTED.md)에 정리했습니다.

## 파일 준비

1. 팀에서 선정한 `20261202-0746_승민_lgbm_raw`의 `model.joblib`, `preprocess.json`, `run_info.json`을 내려받아 `service/artifacts/`에 넣습니다. 앱은 실행 ID와 `split_v2`, `raw`, 특성 69개를 검사합니다. [팀 Drive 모델 폴더](https://drive.google.com/drive/folders/1kFePuR_ZaBx3Xfr_9HUNoHqGFGWHYYc_)
2. `split_v2_test_demo_sequence.csv`를 내려받아 `service/`에 둡니다. **테스트 샘플 불러오기**는 공식 `split_v2` 테스트 행에서 뽑은 유형별 20건, 총 100건을 불러옵니다. 정상 7건·공격 40건·정상 6건·공격 40건·정상 7건 순으로 재생합니다. [팀 Drive 서비스 시연 자료](https://drive.google.com/drive/folders/1TnsiJbrdyjbc48231EznPAZ_RVhZOvg-)
3. 쇼핑몰 상황을 시연하려면 같은 폴더의 `nefty_shopping_mall_scenario.csv`를 **Flow CSV**로 선택한 뒤 **업로드한 CSV 불러오기**를 누릅니다.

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
- 개별 Flow는 공격 점수가 기본 70% 이상이면 **공격 의심**, 40% 이상이고 의심 기준 미만이면 **주의**, 40% 미만이면 **정상 후보**입니다. 구간 배너는 최근 10건이 모두 모였을 때 공격 의심이 5건 이상(임시 기준 50%)이면 **공격 진행 중**으로, 나머지는 **정상**으로 표시합니다. 지속 시간은 구간이 시작한 뒤의 재생 건수에 1초를 곱한 값입니다.
- **처리 성능**은 CSV 읽기·검증 시간, 평균 추론 시간, 단건 실측 P95, 추론 처리량을 보여줍니다. 추론 시간에는 입력 변환·모델 실행·결과 구성이 포함됩니다. 한 번에 여러 건을 분석하면 호출 시간을 건수로 나눠 기록합니다. 네트워크 전송, 재생 대기와 브라우저 표시 시간은 별도입니다.
- 실제 라벨을 인식한 행으로 유형별 재현율을 계산합니다. 분석 이력은 현재 접속 세션에 있으며, 새로고침하면 초기화됩니다. **분석 이력 CSV 다운로드**로 결과를 저장할 수 있습니다.

쇼핑몰 시나리오는 공개 UIA-IOT-IDS의 `split_v2` 검증 샘플에서 고른 Flow 60건입니다. 원본 특성과 라벨을 보존하고 시연 순서와 화면 시각을 구성했습니다. 원본 수집 시각은 파일의 `original_capture_timestamp`에서 확인할 수 있습니다. 현재 범위는 CSV 재생과 접속 중 이력 조회입니다.

## 일괄 처리 시간 다시 측정

모델 세 파일과 기본 테스트 샘플을 준비한 뒤 `service/`에서 실행합니다. 공식 테스트 샘플을 반복한 100건·1,000건·10,000건 입력을 크기별로 9회 처리하고 중앙값을 JSON으로 출력합니다.

**Windows PowerShell**

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath ..\src).Path
.\.venv\Scripts\python.exe benchmark.py --sample split_v2_test_demo_sequence.csv
```

**macOS/Linux**

```sh
PYTHONPATH="$PWD/../src" .venv/bin/python benchmark.py --sample split_v2_test_demo_sequence.csv
```

측정 범위는 CSV 읽기·검증, 모델 추론, 위험 판정, 결과 집계입니다. 업로드와 브라우저 표시 시간은 발표 PC에서 별도로 확인합니다.
