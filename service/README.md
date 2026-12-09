# 네프티파이 대시보드

학습한 LightGBM으로 Flow CSV를 재생하고 공격 유형과 의심 구간을 확인하는 Streamlit 대시보드입니다. 화면 구성과 입력·판정 규칙은 [구현 기능 명세](FUNC_SPEC_IMPLEMENTED.md)에 정리했습니다.

## 파일 준비

사용할 모델 폴더에서 `model.joblib`, `preprocess.json`, `run_info.json`을 내려받고, **팀 Drive 서비스 시연 자료**에서 해당 테스트 CSV를 받습니다. 모델 세 파일은 같은 실행 폴더에서 받습니다. 앱이 실행 ID, 분할 버전, `raw` 전처리, 특성 69개를 확인합니다. [팀 Drive 서비스 시연 자료](https://drive.google.com/drive/folders/1TnsiJbrdyjbc48231EznPAZ_RVhZOvg-)

| 실행 모드 | 모델 파일을 둘 위치 | 테스트 CSV를 둘 위치 | 모델 출처 |
| --- | --- | --- | --- |
| 공식 기본 모델 · `split_v2` · 70:15:15 | `service/artifacts/` | `service/split_v2_test_demo_sequence.csv` | [승민 0746](https://drive.google.com/drive/folders/1kFePuR_ZaBx3Xfr_9HUNoHqGFGWHYYc_) |
| 비교 실험 · `split_v3` · 70:10:20 | `service/artifacts/split_v3/` | `service/split_v3_test_replay_sample.csv` | [현우 0753](https://drive.google.com/drive/folders/1SqmEsfoAjjW66o4uRSqE2HCqkwC3jD5p) |

쇼핑몰 상황을 시연하려면 서비스 시연 자료의 `nefty_shopping_mall_scenario.csv`를 **Flow CSV**로 선택한 뒤 **업로드한 CSV 불러오기**를 누릅니다. 이 예시는 `split_v2` 검증 데이터에서 구성했습니다.

서비스 ZIP을 받았다면 새 빈 폴더에 풉니다. 압축을 푼 폴더의 루트에는 `service/`와 `src/`가 나란히 있어야 합니다. 그 위치에서 아래 실행 명령을 시작합니다.

## 로컬 실행

저장소 루트에서 `service/`로 이동해서 실행합니다. `PYTHONPATH`에 공용 `src/`를 추가하면 `inference.py`가 학습 파이프라인과 같은 `dataset.transform`을 불러옵니다.

**Windows PowerShell**

```powershell
Set-Location service
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path -LiteralPath ..\src).Path
Remove-Item Env:NEFTY_MODEL_PROFILE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8514
```

**macOS/Linux**

```sh
cd service
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
unset NEFTY_MODEL_PROFILE
PYTHONPATH="$PWD/../src" .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8514
```

브라우저에서 [로컬 대시보드](http://127.0.0.1:8514/)를 엽니다. 같은 포트를 사용 중이면 실행 명령의 `8514`를 비어 있는 포트로 바꿉니다.

### 70:10:20 비교 실험 열기

같은 가상 환경에서 `NEFTY_MODEL_PROFILE=split_v3`를 지정하고 앱을 실행합니다. 아래 예시는 8515번 포트를 사용해 기본 화면과 나란히 열 수 있습니다.

**Windows PowerShell**

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath ..\src).Path
$env:NEFTY_MODEL_PROFILE = "split_v3"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8515
```

**macOS/Linux**

```sh
NEFTY_MODEL_PROFILE=split_v3 PYTHONPATH="$PWD/../src" .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8515
```

[로컬 비교 화면](http://127.0.0.1:8515/)에서 **테스트 샘플 불러오기**를 누르면 현재 분할의 테스트 샘플이 열립니다.

## 서버에서 실행 (소개 페이지 + 대시보드, 0753 모델)

`run_server.sh`가 `home.py`를 띄웁니다. 소개 페이지가 첫 화면이고, **관제 대시보드** 메뉴에서 0753(`split_v3`) 모델로 실제 추론합니다. 기본 주소는 `127.0.0.1:8520`입니다.

1. **가상 환경**: `service/`에서 아래 명령을 실행합니다.

   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

   `ensurepip`가 없다는 오류가 나면 관리자가 `sudo apt install python3-venv`를 한 번 실행한 뒤 다시 합니다.
2. **모델과 시연 CSV**: [현우 0753 폴더](https://drive.google.com/drive/folders/1SqmEsfoAjjW66o4uRSqE2HCqkwC3jD5p)의 `model.joblib`, `preprocess.json`, `run_info.json`을 `service/artifacts/split_v3/`에 넣습니다. [서비스 시연 자료](https://drive.google.com/drive/folders/1TnsiJbrdyjbc48231EznPAZ_RVhZOvg-)의 `split_v3_test_replay_sample.csv`와 `nefty_shopping_mall_scenario.csv`는 `service/`에 넣습니다. 내 PC에서 받았다면 `scp`로 옮깁니다.
3. **실행**: `nohup ./run_server.sh > server.log 2>&1 &`. 모델 파일이 빠졌으면 무엇이 없는지 출력하고 멈춥니다. LightGBM이 쓰는 `libgomp`가 시스템에 없으면 scikit-learn에 들어 있는 사본을 자동으로 씁니다.
4. **확인**: `curl -s 127.0.0.1:8520/_stcore/health`가 `ok`면 정상입니다. 종료는 `kill $(pgrep -f "streamlit run home.py")`입니다.

- **포트·모델 바꾸기**: `PORT=8600 ./run_server.sh`, `NEFTY_MODEL_PROFILE=split_v2 ./run_server.sh`(0746 비교 모델, `artifacts/`에 파일 필요).
- **외부 접속**: ngrok 같은 터널의 대상을 `localhost:8520`으로 지정합니다. Streamlit은 WebSocket(`/_stcore/stream`)을 쓰지만 http 터널에서 그대로 동작합니다. 터널 없이 확인할 때는 내 PC에서 `ssh -L 8520:127.0.0.1:8520 <서버>` 후 `http://localhost:8520`을 엽니다.

## CSV 재생과 결과 확인

- 입력은 학습 특성 69개를 담은 UTF-8 CSV입니다. `replay_order`가 없으면 파일 순서대로 재생합니다. 수집 시각, 실제 유형, `src_ip`, `dst_ip`, `target_server`는 선택 정보이며 추론에서는 특성 69개만 사용합니다.
- **자동 재생**, **다음 Flow**, **전체 분석**으로 분석합니다. 상단에서 위험 상태별 건수와 유형별 예측 건수를 보고, 최근 공격 의심 흐름에서 개별 Flow 상세를 확인합니다.
- 개별 Flow는 공격 점수가 기본 70% 이상이면 **공격 의심**, 40% 이상이고 의심 기준 미만이면 **주의**, 40% 미만이면 **정상 후보**입니다. 구간 배너는 최근 10건이 모두 모였을 때 공격 의심이 5건 이상(임시 기준 50%)이면 **공격 진행 중**으로, 나머지는 **정상**으로 표시합니다. 지속 시간은 구간이 시작한 뒤의 재생 건수에 1초를 곱한 값입니다.
- **처리 성능**은 CSV 읽기·검증 시간, 평균 추론 시간, 단건 실측 P95, 추론 처리량을 보여줍니다. 추론 시간에는 입력 변환·모델 실행·결과 구성이 포함됩니다. 한 번에 여러 건을 분석하면 호출 시간을 건수로 나눠 기록합니다. 네트워크 전송, 재생 대기와 브라우저 표시 시간은 별도입니다.
- 실제 라벨을 인식한 행으로 유형별 재현율을 계산합니다. 분석 이력은 현재 접속 세션에 있으며, 새로고침하면 초기화됩니다. **분석 이력 CSV 다운로드**로 결과를 저장할 수 있습니다.

| 로컬 시연 표본 | 구성 | 결과 |
| --- | --- | --- |
| `split_v2` 기본 테스트 | 100건. 정상과 공격 4종 각 20건. 정상 7·공격 40·정상 6·공격 40·정상 7건 순으로 재생 | 공격 의심 80건, 유형 일치 98건, DoS 2건을 DDoS로 예측 |
| `split_v3` 비교 테스트 | 99건. 기존 표본에서 `split_v3` 테스트에 속하는 행만 남김. 정상 19건, 공격 4종 각 20건 | 공격 의심 80건, 유형 일치 97건, DoS 2건을 DDoS로 예측 |

두 테스트 표본은 같은 99건을 공유합니다. 정상 1건이 `split_v3`에서 검증 세트로 이동했습니다. 공통 행의 다섯 유형 점수는 두 모델에서 모두 같았습니다. 전체 시험 성능과 분할 검증은 [구현 기능 명세](FUNC_SPEC_IMPLEMENTED.md#시연-데이터와-모델)에서 확인할 수 있습니다.

쇼핑몰 시나리오는 공개 UIA-IOT-IDS의 `split_v2` 검증 샘플에서 고른 Flow 60건입니다. 원본 특성과 라벨을 보존하고 시연 순서와 화면 시각을 구성했습니다. 원본 수집 시각은 파일의 `original_capture_timestamp`에서 확인할 수 있습니다. 현재 범위는 CSV 재생과 접속 중 이력 조회입니다.

## 일괄 처리 시간 다시 측정

`split_v2` 모델 세 파일과 기본 테스트 샘플을 준비한 뒤 `service/`에서 실행합니다. 기본 테스트 샘플을 반복한 100건·1,000건·10,000건 입력을 크기별로 9회 처리하고 중앙값을 JSON으로 출력합니다.

**Windows PowerShell**

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath ..\src).Path
Remove-Item Env:NEFTY_MODEL_PROFILE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe benchmark.py --sample split_v2_test_demo_sequence.csv
```

**macOS/Linux**

```sh
unset NEFTY_MODEL_PROFILE
PYTHONPATH="$PWD/../src" .venv/bin/python benchmark.py --sample split_v2_test_demo_sequence.csv
```

측정 범위는 CSV 읽기·검증, 모델 추론, 위험 판정, 결과 집계입니다. 업로드와 브라우저 표시 시간은 발표 PC에서 별도로 확인합니다.
