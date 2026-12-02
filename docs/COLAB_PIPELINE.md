# Colab 학습 파이프라인 설계

> 코드는 GitHub, 데이터·결과는 Google Drive, 실행은 Colab에서 한다.
> 기준: README §2·§5~9, `IO_SCHEMA v1`(팀 공유 폴더 `docs/IO_SCHEMA.md`), 기준 Drive `04. 2조 작업 파일`.
> 상태: 설계 초안. Colab에서 아직 실행하지 않았다. 실행 결과는 Colab에서 실제로 나온 출력만 기록한다.

## 1. 역할 분리

```text
GitHub (Nefty)              Google Drive (04. 2조 작업 파일)        Colab (/content, 임시)
─────────────────           ──────────────────────────────         ─────────────────────
src/nefty/  공용 모듈   ──▶  02. 원본 데이터 파일                ──▶ 압축 해제·병합 (첫 실행 1회)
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
| GitHub | `.py` 모듈, 노트북(출력 제거), 문서, 작은 결과 요약 | 원본 CSV·zip, 가공 데이터, 모델 파일, 토큰 |
| Drive | 원본 zip, 공통 분할, 모델 묶음, 지표·실행 기록 | 코드 원본(코드의 정본은 GitHub) |
| Colab `/content` | 압축 해제한 CSV, 내려받은 코드 사본 | 영구 보관이 필요한 모든 것 (런타임 종료 시 삭제) |

## 2. Colab 실행 흐름

```text
① 준비      Drive 마운트 → GitHub 코드 가져오기(REF 고정) → 라이브러리 버전 기록
② 데이터    Drive 통합 CSV(03/merged) 로드. 없으면 원본 zip(zip 안의 zip)을 풀어 Original CSV 75개를 하나로 합쳐 1회 저장
③ 라벨      label-v1 매핑 (Normal·DDoS·DoS·Reconnaissance·Mirai), 나머지 그룹 제외
④ 분할      Drive의 공통 분할(splits/split_v1) 로드. 없을 때만 데이터 담당이 생성
⑤ 전처리    전처리기를 train으로만 fit → train/valid/test에 transform
⑥ 학습      모델 학습, 튜닝은 valid 기준
⑦ 평가      valid 지표 기록. test는 최종 선정 후 1회만
⑧ 저장      Drive 05/runs/<run_id>/ 에 모델 묶음 + 명세 + 지표 + 실행 정보
```

### ① 코드 가져오기

README §5의 단일 파일 다운로드 대신 **저장소를 통째로 clone**한다. 모듈이 여러 개라서 파일마다 URL을 관리하기 어렵기 때문이다.

```python
REF = "develop"          # 개인 실험: feature/이름-작업명 / 최종 비교: 합의한 커밋 SHA
!rm -rf /content/Nefty && git clone -q https://github.com/gomsik811-png/Nefty.git /content/Nefty
!git -C /content/Nefty checkout -q {REF}
import sys; sys.path.insert(0, "/content/Nefty/src")
COMMIT = !git -C /content/Nefty rev-parse HEAD
```

코드를 바꾸면 런타임을 재시작하고 준비 셀부터 다시 실행한다 (import한 모듈은 자동으로 갱신되지 않음).

### ② Drive 경로

- `04. 2조 작업 파일`은 팀원에게 **공유된 폴더**라서 마운트 경로에 바로 보이지 않는다. 각자 Drive에서 `바로가기 추가 → 내 드라이브`를 한 번 해 둔다.
- 경로는 노트북 맨 위 `DRIVE_ROOT` 한 곳에서만 지정한다.
- ⚠️ `04. 데이터 분석/머신런닝/딥런닝` 폴더 이름에 `/`가 들어 있어 Colab 경로로 다루기 어렵다. 코드에서 이 폴더는 사용하지 않는다. 쓰려면 폴더 이름 변경을 권장한다.

## 3. 공용 모듈 (`src/nefty/`)

| 모듈 | 역할 | 담당 |
| --- | --- | --- |
| `config.py` | 클래스 순서, label-v1, 시드, Drive 하위 경로 | 기획·모델 |
| `data.py` | 원본 zip 해제, CSV 로드, 메타/특성 컬럼 분리, 라벨 매핑 | 데이터 |
| `split.py` | 공통 분할 생성·저장·로드 (행 ID 기준) | 데이터 |
| `preprocess.py` | 전처리기 기본 클래스(sklearn 호환) + 명세(manifest) 출력 | 전처리 작성자 |
| `preprocessors/` | 담당자별 전처리기 (`baseline.py` 예시) | 각자 |
| `evaluate.py` | Macro F1, 공격별 Recall, 정상 FPR, 추론시간 | 모델 |
| `artifacts.py` | 실행 결과 묶음 저장·로드, `predict(raw_records)` | 모델·서비스 |

규칙 (README §6 유지):
- import만으로 데이터 로딩·학습이 실행되지 않는다.
- 경로는 인자로 받는다. 개인 경로를 코드에 넣지 않는다.
- 결측 대체·스케일링·특성 선택은 **train에서만 fit**한다.
- 전처리기는 sklearn `Pipeline`에 들어가는 형태로 만든다 → 모델과 한 파일로 저장되어 서비스는 원본 레코드만 넣으면 된다 (IO_SCHEMA ②-1).

## 4. 담당자별 전처리 추가 방법

1. 본인 `feature` 브랜치에서 `src/nefty/preprocessors/<이름>_<설명>.py` 생성
2. `NeftyPreprocessor`를 상속해 `fit`/`transform` 구현, `PREPROCESS_ID` 지정
3. `preprocessors/__init__.py`의 `REGISTRY`에 등록
4. 노트북에서 `PREPROCESS_ID`만 바꿔 실행 → 명세는 `manifest()`가 자동 생성

## 5. 실행 결과 저장 (`05. 모델링 저장/runs/<run_id>/`)

`run_id = <YYYYMMDD-HHMM>_<이름>_<모델>_<preprocess_id>`

| 파일 | 내용 |
| --- | --- |
| `model.joblib` | 전처리기 + 모델 Pipeline (서비스 교체 단위) |
| `manifest.json` | 전처리 명세: 사용 특성·제외 컬럼·변환 (IO_SCHEMA ②-1) |
| `metrics.json` | valid(및 최종 시 test) 지표, 혼동행렬 |
| `run_info.json` | 커밋 SHA, REF, 분할 버전, 시드, 라이브러리 버전, 하이퍼파라미터, 실행 시각 |

결과 비교는 각 `metrics.json`을 모아 표로 만든다. GitHub에는 요약표만 올린다.

## 6. 미확정 (TBD)

| 항목 | 상태 | 확정 시점 |
| --- | --- | --- |
| 공격 그룹 | **확정**: CSV 폴더명 `Original/<그룹>/` → `attack_group` 컬럼 (Benign·DDoS·DoS·Recon·Mirai 사용) | 2026-12-02 zip 구조 확인 |
| 메타·누수 컬럼 | 노트북이 이름 규칙·클래스 1:1 대응으로 자동 탐지, 실행 시 확인 | 첫 실행 |
| 분할 기준 (세션/시간 정보 유무) | 기본은 층화 무작위, 세션 정보 있으면 그룹 분할 | 데이터 확보 후 (D3) |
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
