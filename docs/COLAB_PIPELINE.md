# Colab 학습 파이프라인 설계

> 코드는 GitHub, 데이터·결과는 Google Drive, 실행은 Colab에서 한다.
> 기준: README §2·§5~9, `IO_SCHEMA v1`(팀 공유 폴더 `docs/IO_SCHEMA.md`), 기준 Drive `04. 2조 작업 파일`.
> 상태: 설계 초안. Colab에서 아직 실행하지 않았다. 실행 결과는 Colab에서 실제로 나온 출력만 기록한다.

## 1. 역할 분리

```text
GitHub (Nefty)              Google Drive (04. 2조 작업 파일)        Colab (/content, 임시)
─────────────────           ──────────────────────────────         ─────────────────────
src/ 공용 스크립트 2개 ──▶  02. 원본 데이터 파일                ──▶ 압축 해제·병합 (첫 실행 1회)
                                └ …intr.zip (원본, 수정 금지)
                             03. 데이터 전처리 소스 및 결과 파일   ──▶ 통합 CSV 로드
                                ├ merged/ids_original_merged.csv (+ _info.json)
notebooks/  학습 노트북      03. 데이터 전처리 소스 및 결과 파일        전처리 fit/transform
requirements.txt                └ splits/ 공통 분할                  모델 학습·평가
                             05. 모델링 저장                      ──▶ 결과 묶음 저장
                                └ runs/<run_id>/
```

| 위치 | 저장 대상 | 저장하지 않는 것 |
| --- | --- | --- |
| GitHub | 공용 스크립트(`dataset.py`, `results.py`), 노트북(출력 제거), 문서, 작은 결과 요약 | 원본 CSV·zip, 가공 데이터, 모델 파일, 토큰 |
| Drive | 원본 zip, 공통 분할, 모델 묶음, 지표·실행 기록 | 코드 원본(코드의 정본은 GitHub) |
| Colab `/content` | 압축 해제한 CSV, 내려받은 코드 사본 | 영구 보관이 필요한 모든 것 (런타임 종료 시 삭제) |

## 2. Colab 실행 흐름

```text
① 준비      Drive 마운트 → GitHub 코드 가져오기(REF 고정) → 라이브러리 버전 기록
② 데이터    Drive 통합 CSV(03/merged) 로드. 없으면 원본 zip(zip 안의 zip)을 풀어 Original CSV 75개를 하나로 합쳐 1회 저장
③ 라벨      label-v1 매핑 (Normal·DDoS·DoS·Reconnaissance·Mirai), 나머지 그룹 제외
④ 분할      Drive의 공통 분할(splits/split_v2) 로드. 없으면 생성 (특성이 같은 행을 묶은 그룹 단위 층화, §9)
⑤ 전처리    전처리기를 train으로만 fit → train/valid/test에 transform
⑥ 학습      모델 학습, 튜닝은 valid 기준
⑦ 평가      valid 지표 기록. test는 최종 선정 후 1회만
⑧ 저장      Drive 05/runs/<run_id>/ 에 모델 묶음 + 명세 + 지표 + 실행 정보
```

### ① 코드 가져오기

저장소를 clone하고 `src/`를 경로에 추가한 뒤 `import dataset, results` 한다. 노트북 1번 셀이 이 일을 한다.
코드를 바꾼 뒤에는 1번 셀부터 다시 실행한다 (셀이 이전 import를 지운다).

### ② Drive 경로

- `04. 2조 작업 파일`은 팀원에게 **공유된 폴더**라서 마운트 경로에 바로 보이지 않는다. 각자 Drive에서 `바로가기 추가 → 내 드라이브`를 한 번 해 둔다.
- 경로는 노트북 맨 위 `DRIVE_ROOT` 한 곳에서만 지정한다.
- ⚠️ `04. 데이터 분석/머신런닝/딥런닝` 폴더 이름에 `/`가 들어 있어 Colab 경로로 다루기 어렵다. 코드에서 이 폴더는 사용하지 않는다. 쓰려면 폴더 이름 변경을 권장한다.

## 3. 공용 스크립트 (`src/`)

| 파일 | 하는 일 | 주요 함수 |
| --- | --- | --- |
| `dataset.py` | ① 설정 ② 원본 zip → 통합 CSV ③ 라벨·메타/누수 컬럼 제외 ④ 공통 분할 ⑤ 전처리 ⑥ 묶음 | `load_dataset(preprocess="raw")` → `ds.X_train, ds.y_train, ds.X_valid …` / `transform(raw, prep)` |
| `results.py` | 학습 시간 기록, 평가 지표, 모델 출력(IO_SCHEMA ②), 저장, 보고서, 팀 비교 | `fit`, `evaluate`, `save_run`, `predict_output`, `load_run`, `compare_runs` |

노트북은 4셀이다: ① 준비 ② `ds = dataset.load_dataset(...)` ③ 모델 학습·valid 평가 ④ 저장·보고서·비교.
각자 바꾸는 곳은 ③의 모델 줄과 ②의 `preprocess=` 이름뿐이다.

규칙:
- import만으로 데이터 로딩·학습이 실행되지 않는다. 경로는 `drive_root`로 받고 기본은 자동 탐색.
- 전처리 상태(사용 특성, 대체값 등)는 **train에서만** 계산한다.
- 전처리 상태는 JSON(`preprocess.json`)으로 모델과 함께 저장한다. 서비스는 `dataset.transform(원본, prep)` 후 `model.predict_proba`를 호출한다.
- 평가 지표·출력 형식·보고서는 `results.py`만 쓴다 (팀원 간 비교 기준 통일).

## 4. 전처리 추가 방법

1. `dataset.py` ⑤ 구역에 `def fit_<이름>(X_train, **옵션) -> dict` 작성. 반환 dict에는 `features`(사용 컬럼)와 필요한 키(`fill`, `log1p` …)를 넣는다.
2. 같은 구역의 `PREPROCESSORS`에 `"<이름>": fit_<이름>` 등록.
3. 새로운 종류의 변환이 필요하면 `transform()`에 그 키를 처리하는 줄을 추가한다.
4. 노트북 ②에서 `preprocess="<이름>"`으로 실행.

## 5. 실행 결과 저장 (`05. 모델링 저장/runs/<run_id>/`)

`run_id = <YYYYMMDD-HHMM>_<이름>_<모델>_<preprocess>`

| 파일 | 내용 |
| --- | --- |
| `model.joblib` | 학습된 모델 (전처리된 입력을 받음) |
| `preprocess.json` | 전처리 상태: 사용 특성·제외 컬럼·대체값 등 (`transform`에 그대로 넘김, IO_SCHEMA ②-1) |
| `metrics.json` | valid(및 최종 시 test) 지표, 혼동행렬, 추론 시간 |
| `run_info.json` | 커밋, 브랜치, 분할 버전, 시드, 라이브러리 버전, 모델 파라미터, 처리 과정 |
| `report.md` | 위 json으로 자동 생성한 보고서 |

### 5.1 비교 모델 실험 (`notebooks/01_model_comparison.ipynb`)

LightGBM(기준) · 로지스틱 회귀 · XGBoost · Random Forest · MLP를 **같은 데이터셋·분할·입력 특성**으로 한 번에 학습한다.

- 모델마다 위 표의 run 폴더(`report.md` 포함)를 따로 저장한다.
- 마지막에 `05. 모델링 저장/comparisons/<YYYYMMDD-HHMM>_<이름>/`에 `comparison.md`(비교 보고서)와 `comparison.csv`(전체 지표)를 저장한다.
- 비교 보고서는 EVAL_SELECTION §3 규칙(관문 → Macro F1 순위 → 0.5%p 동점권)을 그대로 적용해 표시한다. 기준은 같은 묶음의 LightGBM이다.
- 로지스틱 회귀·MLP는 결측 대체·표준화를 모델 Pipeline 안에 넣는다. 저장 모델에 포함되므로 서비스는 다른 모델과 똑같이 `dataset.transform` 후 `predict_proba`를 부른다.
- 코드: `results.comparison_table`, `results.apply_selection_rule`, `results.save_comparison`.

## 6. 미확정 (TBD)

| 항목 | 상태 | 확정 시점 |
| --- | --- | --- |
| 공격 그룹 | **확정**: CSV 폴더명 `Original/<그룹>/` → `attack_group` 컬럼 (Benign·DDoS·DoS·Recon·Mirai 사용) | 2026-12-02 zip 구조 확인 |
| 메타·누수 컬럼 | 노트북이 이름 규칙·클래스 1:1 대응으로 자동 탐지, 실행 시 확인 | 첫 실행 |
| 분할 기준 | **확정: split_v2** (특성 동일 행 그룹 단위 층화, §9). 파일·세션 단위 분할은 최종 후보 일반화 확인용 | 2026-12-02 결정 |
| 학습 데이터 규모 | 전처리 결과에 따라 결정 | 전처리 후 |
| Drive 바로가기 경로 이름 | `DRIVE_ROOT` 변수 | 각자 |

## 7. 원본 zip 구조 (2026-12-02 확인)

```text
UIA-IOT-IDS dataset Comprehensive IoT network intr.zip        ← Drive 02 폴더의 원본
└─ UIA-IOT-IDS dataset Comprehensive IoT network intr/
   └─ UIA_IOT_IDS_Plus_Training_Scripts.zip                  ← zip 안의 zip
      └─ UIA_IOT_IDS_Plus_Training_Scripts/UIA_IOT_IDS/dataset/IDS_Dataset/
         ├─ Balanced/<그룹>/*.csv
         └─ Original/<그룹>/*.csv   ← 사용 (Benign 17 · DDoS 10 · DoS 7 · Recon 8 · Mirai 4개)
```

출처: Mendeley 공개 파일 목록(zip 끝의 파일 목록만 조회), 데이터셋 V2.

## 8. 통합 CSV (`03…/merged/ids_original_merged.csv`)

| 컬럼 | 내용 |
| --- | --- |
| `row_id` | 전체 행 고유 번호 (공통 분할의 기준 키) |
| `attack_group` | CSV 폴더명 (Benign, DDoS, DoS, Recon, Mirai, Backdoor …) |
| `attack_type` | CSV 파일명 (DDoS_ICMP_Flood …) |
| `source_file` | 원본 파일명 |
| `label_v1` | Normal·DDoS·DoS·Reconnaissance·Mirai, 제외 그룹은 빈칸 |
| 나머지 | 원본 Flow 통계 컬럼 그대로 (파일마다 다르면 합집합, 없는 값은 빈칸) |

- `ids_original_merged_info.json`: 그룹·파일별 행 수, 파일별 누락 컬럼, 생성 시각.
- 준비 순서: ① Drive에 통합 CSV가 있으면 그대로 사용(정보 파일이 없으면 CSV에서 다시 계산) → ② 같은 세션의 `/content`에 있으면 Drive로 복사만 → ③ 둘 다 없을 때만 원본 zip에서 새로 생성.
- 학습 시 `label_v1`이 있는 행만 읽고, 모델 입력에서는 위 5개 추가 컬럼과 메타 컬럼을 뺀다.

## 9. 공통 분할 split_v2 (2026-12-02)

| 항목 | 내용 |
| --- | --- |
| 방식 | 원본 행은 지우지 않는다. 특성 후보 컬럼(메타·누수·추가 컬럼을 뺀 숫자 컬럼) 값이 완전히 같은 행을 한 그룹(`group_id`)으로 묶고, 그룹 단위로 70/15/15 층화 분할 (seed 42) |
| 층 | 그룹의 라벨. 한 그룹에 라벨이 둘 이상이면 `mixed`. 그룹 수가 10개 미만인 층은 train에 넣음 |
| 파일 | Drive `03…/splits/split_v2.csv` (`row_id, split, group_id`). split_v1 파일은 그대로 둔다 |
| 검증 | 불러올 때마다 두 split에 걸친 그룹이 있으면 오류. 그룹 수·중복 그룹·라벨 충돌 그룹·split별 클래스 비율을 `run_info.json`의 `split_report`에 기록 |
| 바꾼 이유 | 원본 정상 센서 파일 14개에 완전히 같은 행이 파일당 약 33%(총 521,163행, 전부 Normal) 있다. 행 단위 무작위 분할(split_v1)에서는 복사본이 train과 valid/test에 나뉘어 **Normal FPR이 부풀려진다**. 근거와 대안 비교는 `docs/EVAL_SELECTION.md` §2 |
| 주의 | split_v1로 낸 run은 split_v2 결과와 직접 비교하지 않는다. 모델 선정 비교표는 split_v2 결과만 쓴다 |

