# 네프티파이 대시보드

학습한 LightGBM으로 Flow CSV를 재생하고 공격 유형과 의심 구간을 확인하는 Streamlit 대시보드입니다. 화면 구성과 입력·판정 규칙은 [구현 기능 명세](FUNC_SPEC_IMPLEMENTED.md)에 정리했습니다.

## 팀 공용 실행 파일

`feature/명현-nefty-dashboard` 브랜치에는 시연에 사용하는 두 모델의 `model.joblib`, `preprocess.json`, `run_info.json`과 테스트 CSV가 들어 있습니다. 새로 복제하거나 브랜치를 업데이트하면 같은 파일을 사용할 수 있습니다. 앱은 실행 ID, 분할 버전, `raw` 전처리와 특성 69개를 확인합니다.

| 실행 모드 | 모델 파일을 둘 위치 | 테스트 CSV를 둘 위치 | 모델 출처 |
| --- | --- | --- | --- |
| `app.py` 기본 · `split_v2` · 70:15:15 | `service/artifacts/` | `service/split_v2_test_demo_sequence.csv` | [승민 0746](https://drive.google.com/drive/folders/1kFePuR_ZaBx3Xfr_9HUNoHqGFGWHYYc_) |
| `home.py` 기본 · `split_v3` · 70:10:20 | `service/artifacts/split_v3/` | `service/split_v3_test_replay_sample.csv` | [현우 0753](https://drive.google.com/drive/folders/1SqmEsfoAjjW66o4uRSqE2HCqkwC3jD5p) |

관제 대시보드에서 **탐지 시작**을 누르면 `service/nefty_shopping_mall_scenario.csv`의 Flow 60건을 1초에 1건씩 받아 판정합니다. 이 데이터는 `split_v2` 검증 데이터에서 골라 쇼핑몰 상황으로 구성했습니다. 다른 CSV로 시험하려면 `NEFTY_ALLOW_UPLOAD=1`을 지정해 실행합니다. 그러면 사이드바에 CSV 업로드가 나타납니다.

Git에는 서비스 시연용 모델 두 묶음과 소량의 시연 표본을 둡니다. 원본 데이터, 학습 파일과 전체 실험 결과는 [팀 Drive 서비스 시연 자료](https://drive.google.com/drive/folders/1TnsiJbrdyjbc48231EznPAZ_RVhZOvg-) 및 위 학습 실행 폴더에서 관리합니다.

## 로컬 실행

Python 3.12 환경에서 저장소를 준비합니다. 처음 받는 경우 아래 명령을 실행합니다. 이미 같은 브랜치를 받은 경우에는 해당 저장소에서 `git pull --ff-only origin feature/명현-nefty-dashboard`를 실행합니다.

```sh
git clone --branch "feature/명현-nefty-dashboard" --single-branch https://github.com/gomsik811-png/Nefty.git
cd Nefty
```

아래 명령은 저장소 루트에서 시작합니다. 대시보드는 저장소의 공용 `src/dataset.py` 전처리를 불러옵니다.

**Windows PowerShell**

Windows에서는 폴더 경로가 길어도 패키지가 설치되도록 가상 환경을 사용자 앱 데이터 폴더에 만듭니다.

```powershell
Set-Location service
$neftyVenv = Join-Path $env:LOCALAPPDATA 'Nefty\dashboard-venv'
python -m venv $neftyVenv
$neftyPython = Join-Path $neftyVenv 'Scripts\python.exe'
& $neftyPython -m pip install -r requirements.txt
Remove-Item Env:NEFTY_MODEL_PROFILE -ErrorAction SilentlyContinue
& $neftyPython -m streamlit run home.py --server.address 127.0.0.1 --server.port 8514
```

**macOS/Linux**

```sh
cd service
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
unset NEFTY_MODEL_PROFILE
.venv/bin/python -m streamlit run home.py --server.address 127.0.0.1 --server.port 8514
```

브라우저에서 [네프티파이](http://127.0.0.1:8514/)를 열고 **관제 대시보드 → 탐지 시작**을 누릅니다. `home.py`의 기본 모델은 0753이며, Flow 60건을 모두 받으면 공격 의심 40건, 정상 20건이 표시됩니다. 대시보드를 바로 열려면 `app.py`를 진입점으로 사용합니다. 포트가 사용 중이면 `8514`를 비어 있는 포트로 바꿉니다.

### Streamlit Community Cloud 실행

배포 화면에서 브랜치 `feature/명현-nefty-dashboard`, 진입점 `service/home.py`, Python 3.12를 선택합니다. 입구 파일 옆의 `service/requirements.txt`를 사용합니다. [Streamlit 파일 배치 안내](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)

### 70:10:20 비교 실험 열기

`app.py`에서 0753으로 바로 열려면 같은 가상 환경에서 `NEFTY_MODEL_PROFILE=split_v3`를 지정합니다. `home.py`에도 이 환경 변수를 적용할 수 있으며, `split_v2`를 지정하면 0746으로 열립니다.

**Windows PowerShell**

```powershell
$neftyPython = Join-Path $env:LOCALAPPDATA 'Nefty\dashboard-venv\Scripts\python.exe'
$env:NEFTY_MODEL_PROFILE = "split_v3"
& $neftyPython -m streamlit run app.py --server.address 127.0.0.1 --server.port 8515
```

**macOS/Linux**

```sh
NEFTY_MODEL_PROFILE=split_v3 .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8515
```

[로컬 비교 화면](http://127.0.0.1:8515/)에서도 **탐지 시작**으로 같은 Flow 60건을 판정합니다. 두 모델의 판정 결과는 같습니다.

## 서버에서 실행 (프로젝트 소개 · 화면 설계 · 관제 대시보드)

`run_server.sh`가 `home.py`를 띄웁니다. 사이드바에 **프로젝트 소개 → 화면 설계 → 관제 대시보드**가 표시됩니다. **화면 설계**에서 실제 화면의 강조 영역과 설계 근거를 확인합니다. 관제 대시보드는 0753(`split_v3`) 모델로 추론합니다. 기본 주소는 `127.0.0.1:8520`입니다.

1. **가상 환경**: `service/`에서 아래 명령을 실행합니다.

   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

   `ensurepip`가 없다는 오류가 나면 관리자가 `sudo apt install python3-venv`를 한 번 실행한 뒤 다시 합니다.
2. **모델과 시연 CSV**: [현우 0753 폴더](https://drive.google.com/drive/folders/1SqmEsfoAjjW66o4uRSqE2HCqkwC3jD5p)의 `model.joblib`, `preprocess.json`, `run_info.json`을 `service/artifacts/split_v3/`에 넣습니다. [서비스 시연 자료](https://drive.google.com/drive/folders/1TnsiJbrdyjbc48231EznPAZ_RVhZOvg-)의 `split_v3_test_replay_sample.csv`와 `nefty_shopping_mall_scenario.csv`는 `service/`에 넣습니다. 내 PC에서 받았다면 `scp`로 옮깁니다.
3. **실행**: `nohup ./run_server.sh > server.log 2>&1 &`. 모델 파일이 빠졌으면 무엇이 없는지 출력하고 멈춥니다. LightGBM이 쓰는 `libgomp`가 시스템에 없으면 scikit-learn에 들어 있는 사본을 자동으로 씁니다.
4. **확인**: `curl -s 127.0.0.1:8520/_stcore/health`가 `ok`면 정상입니다.

- **포트·모델 바꾸기**: `PORT=8600 ./run_server.sh`, `NEFTY_MODEL_PROFILE=split_v2 ./run_server.sh`(0746 비교 모델, `artifacts/`에 파일 필요).
- **외부 접속**: ngrok 같은 터널의 대상을 `localhost:8520`으로 지정합니다. Streamlit은 WebSocket(`/_stcore/stream`)을 쓰지만 http 터널에서 그대로 동작합니다. 터널 없이 확인할 때는 내 PC에서 `ssh -L 8520:127.0.0.1:8520 <서버>` 후 `http://localhost:8520`을 엽니다.

### 실행 중인 서버 업데이트

서버의 기존 Nefty 저장소에서 현재 브랜치와 작업 상태를 확인한 뒤 업데이트합니다.

```bash
git branch --show-current
git status --short
git pull --ff-only origin 'feature/명현-nefty-dashboard'
```

작업 트리가 깨끗하고 브랜치가 `feature/명현-nefty-dashboard`일 때 적용합니다. 기존 Streamlit 프로세스를 사용하던 방식으로 다시 시작합니다. ngrok은 현재 포트에 연결한 상태로 두고 공개 주소에서 **화면 설계**와 **관제 대시보드**를 확인합니다.

## CSV 재생과 결과 확인

- 입력은 학습 특성 69개를 담은 UTF-8 CSV입니다. `replay_order`가 없으면 파일 순서대로 재생합니다. 수집 시각, 실제 유형, `src_ip`, `dst_ip`, `target_server`는 선택 정보이며 추론에서는 특성 69개만 사용합니다.
- **탐지 시작**, **일시 중지**, **탐지 재개**로 수신을 제어합니다. **다시 재생**은 같은 입력의 재생 기록을 초기화합니다. 사이드바 **초기화**는 기본 시나리오 대기 상태로 돌아갑니다. 상단에서 누적 판정과 유형별 예측 건수를 확인합니다. **Flow 선택**은 최근 Flow를 자동 표시하며, 번호를 직접 선택하면 해당 기록을 유지합니다.
- 개별 Flow는 공격 점수가 기본 70% 이상이면 **공격 의심**, 40% 이상이고 의심 기준 미만이면 **주의**, 40% 미만이면 **정상**입니다. 구간 배너는 10건을 모으기 전에는 **집계 대기**로 표시합니다. 이후 최근 10건 중 공격 의심이 5건 이상이면 **공격 진행 중**, 5건 미만이면 **정상**입니다. 공격 진행 중에는 대표 유형과 시작 Flow 번호도 표시합니다.
- **처리 성능**(기본 접힘)은 평균 추론 시간, 단건 실측 P95, 추론 처리량을 보여 줍니다. 추론 시간에는 입력 변환·모델 실행·결과 구성이 포함됩니다. 한 번에 여러 건을 분석하면 호출 시간을 건수로 나눠 기록합니다. 네트워크 전송, 수신 대기와 브라우저 표시 시간은 별도입니다.
- 정답 라벨이 있는 입력이면 접힌 **검증 · 정답 라벨과 비교** 영역에 유형별 재현율과 예측이 틀린 Flow를 보여 줍니다. 탐지 로그는 현재 접속 세션에 있으며 새로고침하면 초기화됩니다. **탐지 로그 내려받기 (CSV)**로 저장할 수 있습니다.

| 로컬 시연 표본 | 구성 | 결과 |
| --- | --- | --- |
| `split_v2` 기본 테스트 | 100건. 정상과 공격 4종 각 20건. 정상 7·공격 40·정상 6·공격 40·정상 7건 순으로 재생 | 공격 의심 80건, 유형 일치 98건, DoS 2건을 DDoS로 예측 |
| `split_v3` 비교 테스트 | 99건. 기존 표본에서 `split_v3` 테스트에 속하는 행만 남김. 정상 19건, 공격 4종 각 20건 | 공격 의심 80건, 유형 일치 97건, DoS 2건을 DDoS로 예측 |

두 테스트 표본은 같은 99건을 공유합니다. 정상 1건이 `split_v3`에서 검증 세트로 이동했습니다. 공통 행의 다섯 유형 점수는 두 모델에서 모두 같았습니다. 전체 시험 성능과 분할 검증은 [구현 기능 명세](FUNC_SPEC_IMPLEMENTED.md#시연-데이터와-모델)에서 확인할 수 있습니다.

쇼핑몰 시나리오는 공개 UIA-IOT-IDS의 `split_v2` 검증 샘플에서 고른 Flow 60건입니다. 원본 특성과 라벨을 보존하고 시연 순서와 화면 시각을 구성했습니다. 원본 수집 시각은 파일의 `original_capture_timestamp`에서 확인할 수 있습니다. 현재 범위는 CSV 재생과 접속 중 이력 조회입니다.

시연 CSV의 원자료는 Shiyi Zhang, Fabien Sechi, Nadia Saad Noori의 [UIA-IOT-IDS Dataset V2](https://data.mendeley.com/datasets/h23z8f9h3y/2)이며, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)으로 공개되어 있습니다. 네프티 팀은 시연용 행과 모델 특성을 선택하고 공통 라벨과 재생 순서를 추가했습니다.

## 일괄 처리 시간 다시 측정

저장소에 들어 있는 `split_v2` 모델과 기본 테스트 샘플로 `service/`에서 실행합니다. 기본 테스트 샘플을 반복한 100건·1,000건·10,000건 입력을 크기별로 9회 처리하고 중앙값을 JSON으로 출력합니다.

**Windows PowerShell**

```powershell
$neftyPython = Join-Path $env:LOCALAPPDATA 'Nefty\dashboard-venv\Scripts\python.exe'
Remove-Item Env:NEFTY_MODEL_PROFILE -ErrorAction SilentlyContinue
& $neftyPython benchmark.py --sample split_v2_test_demo_sequence.csv
```

**macOS/Linux**

```sh
unset NEFTY_MODEL_PROFILE
PYTHONPATH="$PWD/../src" .venv/bin/python benchmark.py --sample split_v2_test_demo_sequence.csv
```

측정 범위는 CSV 읽기·검증, 모델 추론, 위험 판정, 결과 집계입니다. 업로드와 브라우저 표시 시간은 발표 PC에서 별도로 확인합니다.
