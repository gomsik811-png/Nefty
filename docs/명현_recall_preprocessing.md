# 명현 전처리 후보: 방향 비대칭 파생 특성 (`myeonghyun_direction`)

> 목표: 정상·DDoS·DoS·Mirai·Recon 분류에서 **공격 유형을 놓치는 건수**를 줄인다.
> 상태: valid 비교 1회 실행 완료 (Colab, 2026-12-02 05:46, commit `c16a447`). 결과는 Colab에서 실제로 얻은 출력만 기록한다 (5장).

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

## 5. 실행 결과 (valid, Colab 1회)

- 실행: 2026-12-02 05:46, commit `c16a447`, Python 3.13.18 · pandas 2.2.3 · scikit-learn 1.6.1 · lightgbm 4.6.0
- 분할: split_v1 (md5 `f86f17df1e1483890a6d1bdeea957aaf`), train 1,746,938 / valid 374,344 사용, test 374,344행 미사용
- 학습 표본: train 전체 (샘플링·균형화 없음), 모델 기본 설정 + `random_state=42`

| 모델 | 전처리 | DDoS 재현율 / 놓침 | DoS 재현율 / 놓침 | Recon 재현율 / 놓침 | Mirai 재현율 / 놓침 | 공격 놓침 합계 (정상으로) | 정상 오탐률 | Macro F1 | 1건 전처리 ms | 1건 전처리+추론 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DT | raw | 96.8702% / 1,601 | 94.6023% / 1,503 | 99.8904% / 30 | 100.0000% / 0 | 3,134 (0) | 0.0000% | 0.9826 | 6.978 | 9.325 |
| DT | direction | 96.9308% / 1,570 | 94.5304% / 1,523 | 99.8868% / 31 | 100.0000% / 0 | 3,124 (0) | 0.0000% | 0.9827 | 21.219 | 16.987 |
| LGBM | raw | 98.6042% / 714 | 94.5017% / 1,531 | 99.8758% / 34 | 99.9921% / 2 | 2,281 (40) | 0.2024% | 0.9854 | 7.171 | 9.385 |
| LGBM | direction | 98.6980% / 666 | 94.8285% / 1,440 | 99.9014% / 27 | 100.0000% / 0 | 2,133 (0) | 0.0000% | 0.9881 | 16.416 | 17.335 |

놓친 건수 변화 (후보 − 기준선, 음수가 개선)

| 모델 | DDoS | DoS | Recon | Mirai | 합계 | 정상 오탐 건수 |
| --- | --- | --- | --- | --- | --- | --- |
| DT | −31 | +20 | +1 | 0 | −10 | 0 |
| LGBM | −48 | −91 | −7 | −2 | −148 | −491 |

해석
- LightGBM: 공격 놓침 148건(6.5%) 감소, 정상으로 놓친 공격 40→0, 정상 오탐 491→0. DoS 재현율 +0.33%p로 가장 큰 개선.
- Decision Tree: 사실상 변화 없음 (DDoS −31, DoS +20). 남은 놓침은 여전히 DDoS↔DoS 혼동이 대부분.
- 시간: 단일 측정이며 DT 후보는 전처리(21.2 ms)가 전처리+추론(17.0 ms)보다 길게 나와 평균에 이상값이 섞인 것으로 보인다. p50·p95는 `results.json` 참고. 1행 pandas 처리 기준 후보가 약 7~10 ms 더 든다.
- 한계: 실행 1회·split 1개. split_v1은 중복 미제거라 절대값보다 상대 비교로 본다. LGBM raw의 정상 오탐 491건이 후보에서 0이 된 것은 특성 효과인지 추가 확인이 필요하다.

## 6. 재검증 (`experiments/verify_direction.py`, 아직 실행 전)

5장 결과가 우연인지 확인한다. 같은 split_v1 train/valid, 같은 모델 설정, test 미사용.

| 확인 | 방법 | 보는 것 |
| --- | --- | --- |
| 재실행 일치 | raw를 같은 설정으로 한 번 더 학습 | 학습 자체가 흔들리는지 (예측이 다른 valid 행 수) |
| McNemar 검정 | 같은 valid 행에서 raw만 틀림 vs 후보만 틀림 (전체·공격·정상) | 차이가 우연으로 설명되는지 (p값) |
| 정상 오탐 분해 | 정상을 어떤 공격으로 봤는지, raw 오탐을 후보가 맞혔는지 | LGBM 491건의 정체 |
| 파생 특성 중요도 | LGBM gain, DT impurity 비중·순위 | 후보 모델이 파생 5개를 실제로 쓰는지 |
| train 재표본 반복 | train 클래스별 50%를 seed만 바꿔 3회 | 변화가 매번 같은 방향인지 |
| Flow 1건 시간 | raw·후보 번갈아 1,000건, p50·p95 + 순수 Python `derive_record` | 5장 평균의 이상값 영향 제거 |

```python
!cd /content/Nefty && git pull -q && PYTHONPATH=src python -m unittest discover -s tests -v
!python /content/Nefty/experiments/verify_direction.py \
    --merged "{P}/03. 데이터 전처리 소스 및 결과 파일/merged/ids_original_merged.csv" \
    --split  "{P}/03. 데이터 전처리 소스 및 결과 파일/splits/split_v1.csv" \
    --out    "{P}/05. 모델링 저장/runs"
```

- 학습 횟수: 모델마다 전체 train 3회(raw·후보·raw 재실행) + 50% 표본 6회. 5장 실행보다 2~3배 오래 걸린다.
- 시간을 줄이려면 `--models lgbm` 또는 `--repeats 2`.
