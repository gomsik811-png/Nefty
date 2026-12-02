# 명현 전처리 후보: 방향 비대칭 파생 특성 (`myeonghyun_direction`)

> 목표: 정상·DDoS·DoS·Mirai·Recon 분류에서 **공격 유형을 놓치는 건수**를 줄인다.
> 상태: 코드·예시 변환 확인 완료. **실제 데이터 비교는 아직 실행하지 않았다.** 결과는 Colab에서 실제로 얻은 출력만 기록한다.

## 1. 팀원 방식 (2026-12-02 확인)

| 항목 | 수성 `raw` / `baseline` | 승민 `preprocessing.ipynb` | 이번 후보 |
| --- | --- | --- | --- |
| 결측·inf | raw: inf→결측, 대체 없음 / baseline: train 중앙값 대체 | 결측·문자·inf 행 삭제 (실제 0행) | raw와 동일 (inf→결측, 대체 없음) |
| 중복 | 처리 없음 | 메타+특성 기준 중복 521,163행 삭제 | 처리 없음 (공통 분할 split_v1을 그대로 쓰기 위해) |
| 특성 선택 | 메타·문자 컬럼 제외, baseline은 상수 컬럼 제거 | 메타 6개 제외 | raw와 같은 원본 69개 |
| 특성 생성 | 없음 (baseline 선택 옵션 log1p만) | 없음 | **방향 파생 5개 추가** |
| 샘플링 | 없음 (`SAMPLE_PER_CLASS=None`) | 없음 | 없음 |
| 분할 | split_v1: 라벨 층화 무작위 70/15/15 | 정상은 수집 기간, 공격은 세부 라벨 단위로 분리 | split_v1 (팀 공통) |

확인한 자료
- GitHub `origin/feature/수성-colab-pipeline` @ `af181f8`: `src/nefty/preprocess.py`, `preprocessors/raw.py`·`baseline.py`, `split.py`, `evaluate.py`, `notebooks/00_train_template.ipynb`, `docs/COLAB_PIPELINE.md`
- Drive `05. 모델링 저장/runs/`: `20261202-0317_수성_lgbm_raw`, `20261202-0320/0321_수성_dt_raw` (manifest·report)
- Drive `03…/notebook/preprocessing.ipynb` (승민, 2026-12-02 수정본)
- 현우: 공유 브랜치·Drive 자료 없음

기준선의 놓침은 대부분 **DDoS↔DoS 혼동**이다 (valid, 수성 run 보고서).

| 모델 | DDoS→DoS | DoS→DDoS | DoS 재현율 | DDoS 재현율 |
| --- | --- | --- | --- | --- |
| LightGBM raw | 671 | 1,487 | 94.50% | 98.60% |
| Decision Tree raw | 1,577 | 1,501 | 94.60% | 96.87% |

## 2. 후보와 선택 이유

원본에는 `down_up_ratio`(수신/송신 **패킷 수** 비율)가 이미 있어 패킷 비중만 추가하면 중복이다.
이 후보는 패킷 수 비율로는 보이지 않는 **바이트와 패킷의 방향 비대칭**을 더한다.

| 특성 | 계산 |
| --- | --- |
| `dir_fwd_byte_share` | 송신 바이트 / 전체 바이트 |
| `dir_byte_pkt_share_gap` | 송신 바이트 비중 − 송신 패킷 비중 (> 0: 송신 패킷이 상대적으로 큼) |
| `dir_mean_len_log_ratio` | log1p(송신 평균 크기) − log1p(수신 평균 크기) |
| `dir_iat_mean_log_ratio` | log1p(송신 평균 간격) − log1p(수신 평균 간격) |
| `dir_bwd_silent` | 수신 패킷이 0이면 1 |

- 행 하나로만 계산하고 학습하는 값이 없어, 학습·검증·서비스 추론에서 같은 결과가 나온다.
- 계산할 수 없는 값(분모 0, 결측·음수·inf)은 0이 아니라 결측으로 둔다.
- 실제 라벨·원본 파일명·재생 순서 등 메타는 입력 목록에 들어오면 fit에서 거부한다.
- 가설: DDoS와 DoS는 출발지 수가 다르지만 IP는 메타라 쓸 수 없다. 방향별 크기·간격 비대칭이 둘을 가르는 데 도움이 되는지 확인한다. 도움이 안 될 수도 있다.

## 3. 비교 실행 (Colab)

```python
REF = "feature/명현-recall-preprocessing"
!rm -rf /content/Nefty && git clone -q https://github.com/gomsik811-png/Nefty.git /content/Nefty
!git -C /content/Nefty checkout -q {REF}
!pip -q install lightgbm
P = DRIVE_ROOT  # 04. 2조 작업 파일 경로
!python /content/Nefty/experiments/compare_direction.py \
    --merged "{P}/03. 데이터 전처리 소스 및 결과 파일/merged/ids_original_merged.csv" \
    --split  "{P}/03. 데이터 전처리 소스 및 결과 파일/splits/split_v1.csv" \
    --out    "{P}/05. 모델링 저장/runs"
```

- train으로 학습, valid로 평가. test 행은 읽을 때 버린다.
- 모델 설정 고정: Decision Tree·LightGBM 기본 하이퍼파라미터, `random_state=42` (팀 기준선과 동일). 두 전처리는 같은 학습 행을 쓴다.
- 출력: 공격 4종 재현율·놓친 건수(정상으로 놓친 건수 포함), 정상 오탐률, Macro F1, Flow 1건 전처리·전처리+추론 시간.
- 메모리가 부족하면 `--train-sample-per-class 100000` (train에만 적용, 두 전처리 같은 행).

## 4. 유의사항

- split_v1은 중복을 제거하지 않은 무작위 분할이다. 원본 중복 521,163행(승민 노트북 기준)이 train과 valid에 함께 들어가 있을 수 있어, 두 전처리 모두 성능이 과대평가될 수 있다. 전처리 간 **상대 비교**로 해석한다.
- `src/nefty_prep`는 develop에 `src/nefty`가 아직 없어 독립 패키지로 만들었다. 병합 후 `nefty.preprocessors.REGISTRY`에 등록하면 된다.
