# 프로젝트 소개 페이지

발표 자료 v5의 흐름(추진 배경 → 목표 → 데이터·주요 컬럼 → 모델·비교 → 서비스 → 시연 → 한계 → 팀)을 한 화면에 한 장씩 넘겨 보는 발표용 페이지입니다. 관제 대시보드(`app.py`) 옆에 메뉴로 붙고, 대시보드 코드는 바꾸지 않습니다.

## 열기

`service/` 폴더에서 `app.py` 대신 `home.py`를 실행합니다. 가상 환경과 `PYTHONPATH` 준비는 [서비스 README](../README.md)와 같습니다.

```sh
PYTHONPATH="$PWD/../src" .venv/bin/python -m streamlit run home.py --server.address 127.0.0.1 --server.port 8514
```

- 첫 화면은 **프로젝트 소개**입니다. 사이드바의 **관제 대시보드**나 **관제 대시보드에서 직접 재생** 버튼으로 대시보드에 들어갑니다.
- 슬라이드는 스크롤이나 PageDown·스페이스 키로 한 장씩 넘어갑니다. 오른쪽 점을 누르면 해당 장으로 이동합니다.
- 대시보드만 열려면 지금처럼 `streamlit run app.py`를 쓰면 됩니다.
- 소개 페이지는 모델 파일과 시연 CSV 없이도 열립니다.
- 현재 모델은 0753(split_v3)입니다. 대시보드를 같은 모델로 시연하려면 `NEFTY_MODEL_PROFILE=split_v3`를 지정하고 `artifacts/split_v3/`에 0753 모델 파일을 둡니다([서비스 README](../README.md#701020-비교-실험-열기)). 지정하지 않으면 대시보드는 0746으로 열립니다. 두 실행은 같은 학습 결과라 판정은 같습니다.

## 파일

| 파일 | 역할 |
| --- | --- |
| `../home.py` | 진입점. `st.navigation`으로 소개 페이지와 `app.py`를 등록 |
| `page.py` | Streamlit 페이지. 슬라이드 HTML, 구성도 이미지, 시연 재생, 대시보드 이동 버튼 배치 |
| `slides.py` | `content.json`으로 슬라이드 HTML과 시연 재생 컴포넌트를 만듦 (표준 라이브러리만 사용) |
| `content.py` | 내용·시연 요약 읽기와 구간 상태 계산 |
| `content.json` | 슬라이드의 문구·수치·출처. 수치가 바뀌면 이 파일만 고침 |
| `demo_summary.json` | 쇼핑몰 시나리오 60건 재생 결과(건수와 구간 상태 전환) |
| `build_demo_summary.py` | 시연 CSV를 대시보드와 같은 모델·규칙으로 분석해 `demo_summary.json`을 다시 만듦 |
| `feature_correlation.py` | 특성 69개와 공격 유형의 상관(상관비 η, 공격 여부 r)을 계산. Colab에서 실행 |
| `colab_feature_correlation.ipynb` | 위 코드를 split_v3 학습 데이터로 돌리는 Colab 노트북 (`make_colab_notebook.py`로 생성) |
| `feature_correlation.json` | Colab 결과. 있으면 **주요 컬럼** 장에 상위 5개 표시, 없으면 "계산 대기" 표시 |
| `portfolio.css` | 소개 페이지 전용 스타일 |
| `architecture.png` | 팀 draw.io 시스템 구성도 (발표 17p) |

## 수치 기준

- 모델 성능은 Colab 학습 결과 보고서(0746, 0753)의 출력만 씁니다.
- 서비스 수치와 시연 결과는 [구현 기능 명세](../FUNC_SPEC_IMPLEMENTED.md)의 로컬 통합 검증 기록을 씁니다.
- 지금 `demo_summary.json`은 그 기록을 옮긴 것입니다(`"generated_by": "record"`). 모델 파일과 `nefty_shopping_mall_scenario.csv`가 있으면 아래 명령으로 실제 재생 결과로 바꿀 수 있습니다. 원본 행은 저장하지 않습니다.

```sh
PYTHONPATH="$PWD/../src" .venv/bin/python -m portfolio.build_demo_summary nefty_shopping_mall_scenario.csv
```

### 주요 컬럼 상관계수 (Colab)

1. Colab에서 `colab_feature_correlation.ipynb`를 열고 `런타임 → 모두 실행`합니다. split_v3 학습 데이터 1,747,183행으로 계산합니다(약 3~5분).
2. 결과가 Drive `05. 모델링 저장/analysis/feature_correlation_split_v3.json`에 저장됩니다.
3. 이 파일을 `service/portfolio/feature_correlation.json`으로 복사하면 페이지에 상위 5개가 나타납니다.
4. 지금 들어 있는 결과는 2026-12-08 06:54 Colab 실행분입니다. 슬라이드 제목(`result_title`)과 해석 문장(`result_notes`)은 이 결과로 썼으므로, 결과를 바꾸면 `content.json`의 두 항목과 `result_features`도 함께 고칩니다. 테스트가 상위 5개와 `result_features`가 같은지 확인합니다.

`feature_correlation.py`를 고치면 `python -m portfolio.make_colab_notebook`으로 노트북을 다시 만듭니다. 테스트가 두 파일이 같은지 확인합니다.

## 테스트

```sh
PYTHONPATH="$PWD/../src" .venv/bin/python -m unittest discover -s tests
```

`tests/test_portfolio.py`는 출처 누락, 유형 이름·색의 대시보드 일치, 시연 요약 검증, 구간 상태 계산, 상관 계산과 주요 컬럼 표시, 노트북과 코드 일치, 소개 페이지 열기와 대시보드 이동을 확인합니다.
