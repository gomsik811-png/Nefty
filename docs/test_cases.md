# 테스트 케이스 표 · 넷프티(2조) 네프티파이 대시보드

이 표를 먼저 쓰고 확인을 받은 뒤 `tests/` 코드로 옮긴다. 단위 테스트는 `tests/unit`, 통합 테스트는 `tests/integration`에 둔다. 실행 결과는 `results/`에 txt로 저장하고, 판정은 `docs/test_report.md`에 적는다. 범위와 합격 기준은 [테스트 계획서](test_plan.md)를 따른다.

흐름과 확인 지점:

```text
CSV 파일 ─①→ 입력 점검(read_flows) ─②→ 전처리(transform) ─③→ LightGBM(FlowModel.predict)
        ─④→ Flow 판정(risk_status) ─⑤→ 구간 상태(window_status) ─⑥→ 대시보드 화면·CSV 내보내기
```

① 잘못된 CSV를 이유와 함께 거절하는가 ② 69개 특성이 학습 때와 같은 순서로 들어가는가 ③ 학습 기록과 같은 점수가 나오는가 ④ 70%·40% 경계에서 판정이 맞는가 ⑤ 10건 중 5건 기준이 맞는가 ⑥ 화면 숫자가 계산 결과와 같은가

## 단위 테스트 5개

세 질문(틀리면 뒤 결과가 전부 틀어지는가, 오류 없이 조용히 넘어가는가, 기간 중 자주 바뀌는가)에 "예"가 많은 함수부터 골랐다.

| ID | 대상 | 입력 | 기대 결과 | 판정 기준 |
| --- | --- | --- | --- | --- |
| U1-a | `make_split()` (`src/dataset.py`) | 만든 데이터 1,000그룹 · 5클래스. 그룹마다 1~3행(같은 특성 행) | 같은 그룹의 행은 모두 같은 split. 클래스마다 train·valid·test 비율이 70·15·15 근처 | 두 split 이상에 걸친 그룹 0개, 클래스별 비율 차이 ±2%p 이내 (split이 그룹 단위로 정해지므로 그룹 수로 잰다) |
| U1-b | `make_split()` | 그룹이 3개뿐인 클래스를 하나 섞은 데이터 | 그 클래스의 그룹은 모두 train | 해당 클래스의 valid·test 행 0개 |
| U1-c | `make_split()` | U1-a와 같은 입력을 두 번 | 두 결과가 같음(seed 42) | 행마다 split이 완전히 일치 |
| U2-a | `transform()` (`src/dataset.py`) | 0746 `preprocess.json` + 69개 특성의 열 순서를 뒤섞고 메타 열(`src_ip`, `replay_order`)을 더한 3행 | 출력 열이 `preprocess.json`의 69개 순서와 같고 메타 열은 빠짐. 자료형 float32 | 열 이름·순서 일치, dtype float32 |
| U2-b | `transform()` | `Rate`에 `inf`, `Srate`에 `-inf`가 있는 행 | 두 값이 결측(NaN)이 되고 다른 값은 그대로 | inf 0개, 나머지 값 일치 |
| U2-c | `transform()` | `Rate` 열을 뺀 입력 | `KeyError`, 메시지에 `MISSING_FEATURE` | 오류가 나야 통과 |
| U3-a | `FlowModel.load()` (`service/inference.py`) | 정상 0746 묶음(`artifacts/`), 정상 0753 묶음(`artifacts/split_v3/`), 각각에 맞는 실행 ID·분할 | 둘 다 불러옴. 특성 69개, 클래스 5개 | 오류 없음 |
| U3-b | `FlowModel.load()` | 0753 묶음을 `expected_split="split_v2"`로 | `ValueError` "필요한 데이터 분할은 split_v2" | 오류가 나야 통과 |
| U3-c | `FlowModel.load()` | 0746 묶음을 0753 실행 ID로 | `ValueError` "필요한 학습 결과는" | 오류가 나야 통과 |
| U3-d | `FlowModel.load()` | 임시 폴더에 복사한 0746 묶음에서 `preprocess.json`의 클래스 순서만 바꿈 | `ValueError` "raw · 69개 특성 · 5개 클래스 순서" | 모델 파일을 읽기 전에 거절 |
| U3-e | `FlowModel.load()` | 같은 방식으로 `features`의 앞 두 개만 자리 바꿈 | `ValueError` "클래스 또는 입력 컬럼이 일치하지 않아요" | 오류가 나야 통과 |
| U4-a | `risk_status()` (`service/app.py`) | 공격 점수 0.70, 0.6999, 0.40, 0.3999 · 의심 기준 70 | 공격 의심, 주의, 주의, 정상 | 네 값 모두 일치 |
| U4-b | `risk_status()` | 공격 점수 0.85 · 의심 기준 90 | 주의 | 일치 |
| U4-c | `window_status()` (`service/monitoring.py`) | 판정 기록 ① 9건 모두 공격 의심 ② 10건 중 공격 의심 5건 ③ 10건 중 4건 ④ 빈 기록 | ① 정상 ② 공격 진행 중 ③ 정상 ④ 정상, 집계 0건 | 네 상태 모두 일치 |
| U4-d | `window_status()` | 최근 10건 중 공격 의심이 DDoS 3건, DoS 3건이고 가장 최근 것이 DoS | 대표 유형 DoS | 일치 |
| U5-a | `read_flows()` (`service/inference.py`) | 정상 CSV(`split_v2_test_demo_sequence.csv`, 100건) | 100행을 읽고 `replay_order` 순으로 정렬. 실제 유형 열이 채워짐 | 행 수 100, 순번 1~100 |
| U5-b | `read_flows()` | 잘못된 CSV 6종: ① 빈 파일 ② 헤더만 있음 ③ `Rate` 열 누락 ④ 같은 열 이름 두 번 ⑤ `Rate`에 "abc" ⑥ `replay_order`가 0 또는 중복 | ① "첫 줄에 컬럼 이름이 필요해요" ② "분석할 Flow가 없어요" ③ "필수 특성 1개 누락" ④ "중복 컬럼 이름" ⑤ "숫자로 읽을 수 없는 특성 값" ⑥ "1 이상의 정수" / "재생 순번이 중복" | 6종 모두 `ValueError`, 메시지에 해당 문구 |
| U5-c | `session_csv_source()` (`service/csv_picker.py`) | ① 5MB를 1바이트 넘는 CSV ② 확장자가 `.txt`인 파일 ③ 정상 CSV | ① "최대 5MB" ② "CSV 파일을 선택해 주세요" ③ 내용을 그대로 돌려줌 | ①② 오류, ③ 바이트 일치 |

## 통합 테스트 3개

| ID | 시나리오 | 입력 | 측정 | 합격 기준 |
| --- | --- | --- | --- | --- |
| I1 | CSV 입력 → 판정 → 구간 상태 흐름. 화면과 같은 순서로 `session_csv_source` → `read_flows` → `FlowModel.predict` → `risk_status` → `window_status`를 부른다 (0746) | ① `split_v2_test_demo_sequence.csv` 100건 ② `Rate` 열을 뺀 CSV ③ 다시 ① | 결과 행 수, 공격 의심 건수, 구간 상태가 바뀐 순번, 오류 메시지 | ① 100건, 공격 의심 80건, 구간 상태 `#1 정상 → #12 공격 진행 중 → #53 정상 → #58 공격 진행 중 → #99 정상` ② "필수 특성" 오류, 프로그램 멈춤 없음 ③ ①과 같은 결과 |
| I2 | 노트북 test 예측과 서비스 예측 일치 | 0746: `split_v2_test_demo_sequence.csv` 100건 + `reference/test_predictions_0746.csv`. 0753: `split_v3_test_replay_sample.csv` 99건 + `reference/test_predictions_0753.csv` | Flow별 다섯 유형 점수의 최대 차이, 예측 유형이 바뀐 Flow 수 | 차이 1e-5 초과 0건, 예측 유형 변경 0건 (두 모델 각각) |
| I3 | 단건 추론 시간과 안정성 | `split_v2_test_demo_sequence.csv` 100건을 1건씩 `FlowModel.predict`로 3바퀴 = 300회 (0746) | 오류 건수, p50, p95 (ms) | 오류 0건, p95 50ms 이하. 첫 요청 제외, 3회 실행 중 가운데 값, 서버 안에서 측정 |

I2의 기준 기록 파일은 Colab(`notebooks/10_test_reference.ipynb`)에서 같은 테스트 행을 학습 노트북의 모델로 예측해 만든다. 열은 `replay_order`, `row_id`, 라벨, 다섯 유형 점수, 예측 유형이다.

0746과 0753은 트리가 똑같은 모델이다(train 행, 시드, 학습 설정이 같음). 두 CSV에 함께 들어 있는 99건은 두 모델의 점수가 끝자리까지 같다. I2는 모델마다 따로 판정하지만, 두 모델이 서로 다른 점수를 내는지는 보지 않는다.

## 화면 손 시험 7개

사람이 브라우저에서 직접 확인한다. 결과와 캡처는 `docs/manual_ui_check.md`에 적고, 캡처 파일은 `results/`에 둔다. 업로드가 필요한 M3~M5는 `NEFTY_ALLOW_UPLOAD=1`로 실행한다.

| ID | 할 일 | 기대 결과 |
| --- | --- | --- |
| M1 | `home.py` 실행 후 브라우저로 열기 | 소개 페이지가 첫 화면. 관제 대시보드로 가면 사이드바에 "탐지 모델 LightGBM · 20261204-0753_현우_lgbm_raw" 표시. 0746과 트리가 같은 모델이라 판정 결과로는 구분되지 않으므로 이 실행 ID 표시로 모델을 확인한다 |
| M2 | 관제 대시보드 → **탐지 시작**, 60건을 끝까지 받기 | 1초에 1건씩 늘어남. 끝나면 공격 의심 40건, 정상 20건. 배너가 #12에서 공격 진행 중, #56에서 정상 |
| M3 | `app.py`(0746)에서 `split_v2_test_demo_sequence.csv`를 올리고 DoS인데 DDoS로 예측된 Flow 상세 열기 | 상세에 실제 유형 DoS, 예측 DDoS. 배너에 DDoS·DoS 혼동 안내. 서비스는 통과, 모델은 틀림(학습 기록과 같은 결과)으로 기록 |
| M4 | `Rate` 열을 뺀 CSV 올리기 | "필수 특성 1개 누락" 오류 안내. 앱이 멈추지 않음 |
| M5 | 라벨 열을 지운 CSV 올리기 | 정답 비교 영역에 재현율 없이 예측 건수만 표시 |
| M6 | 공격 의심 기준을 70%에서 90%로 바꾸기 | 이미 받은 Flow의 판정이 저장된 점수로 다시 계산되고 70% 기준 대비 변경표가 생김 |
| M7 | **탐지 로그 내려받기 (CSV)** 후 스프레드시트로 열기 | 한글이 깨지지 않음(UTF-8 BOM). `=`로 시작하는 주소·서버명이 수식이 아니라 글자로 보임 |
