# Nefty — 네트워크 공격 탐지 프로젝트

트래픽 데이터를 분석하고, 전처리와 머신러닝 모델 조합에 따른
네트워크 공격 분류 성능을 비교하는 4인 팀 프로젝트입니다.

## 1. 개발 환경

| 도구 | 용도 |
|---|---|
| Google Colab | 데이터 분석, 전처리 실행, 모델 학습 및 평가 |
| GitHub | Python 스크립트·노트북 관리, 코드 리뷰 |
| 데이터 공유 저장소 | CSV·공통 분할·학습 결과 공유 — 위치 추후 확정 |

## 2. 작업 방식

공용 Python 스크립트는 GitHub에서 관리하고,
각자의 Colab 노트북에서 URL로 가져와 import하여 사용합니다.

```text
GitHub의 공용 스크립트
        ↓ URL로 다운로드
Colab에서 함수 import
        ↓
공통 데이터·분할로 전처리 및 모델 학습
        ↓
성능 평가 및 결과 기록
```

Colab의 `/content`는 개인 PC가 아닌 Google 서버의 임시 저장 공간입니다.
다운로드한 스크립트와 파일은 런타임 종료 시 사라질 수 있으므로,
새 런타임에서는 준비 셀을 다시 실행합니다.

## 3. 브랜치 운영

```text
main
└── develop
    ├── feature/이름-작업명
    ├── feature/이름-작업명
    └── feature/이름-작업명
```

| 브랜치 | 용도 |
|---|---|
| main | 최종 검증된 완성본 |
| develop | 팀원들의 작업을 통합하고 검증 |
| feature/* | 개인별 스크립트·노트북 작업 |

### 작업 순서

1. 최신 `develop`에서 본인의 `feature` 브랜치를 생성합니다.
2. 본인 브랜치에서 Python 스크립트와 노트북을 작성합니다.
3. 변경 사항을 커밋하고 `feature → develop` PR을 생성합니다.
4. 팀원 리뷰 후 `develop`에 병합합니다.
5. 프로젝트 완성 후 통합 검증을 거쳐 `develop → main`으로 반영합니다.

최초 저장소 초기화를 제외하고 `main`과 `develop`에는 직접 커밋하지 않습니다.

## 4. 파일 구성 예정

```text
Nefty/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 00_colab_setup.ipynb
│   └── 팀원별_학습.ipynb
└── src/
    └── preprocessing.py
```

- `notebooks/`: 데이터 분석, 함수 호출, 모델 학습 및 결과 확인
- `src/`: 다른 노트북에서 재사용할 Python 함수
- `requirements.txt`: 팀 공통 라이브러리와 버전
- `.gitignore`: 데이터·모델·임시 파일 등 Git 제외 대상

위 구조는 초기 계획이며, 담당자가 구현하면서 추가합니다.
여러 전처리를 비교할 경우 담당자별 모듈로 분리합니다.

## 5. Colab에서 공용 스크립트 불러오기

아래 예시는 GitHub에 `src/preprocessing.py`와
`preprocess_data` 함수가 구현된 뒤 사용할 수 있습니다.
실제 모듈명과 함수명은 팀에서 합의하여 변경합니다.

### 스크립트 다운로드

```python
from pathlib import Path
from urllib.request import urlretrieve
import sys

OWNER = "gomsik811-png"
REPO = "Nefty"

# 통합 코드 확인: develop
# 개인 코드 확인: feature/이름-작업명
# 최종 비교 실험: 팀에서 합의한 동일 커밋 SHA
REF = "develop"

module_dir = Path("/content/nefty_modules")
module_dir.mkdir(parents=True, exist_ok=True)

url = (
    f"https://raw.githubusercontent.com/"
    f"{OWNER}/{REPO}/{REF}/src/preprocessing.py"
)

urlretrieve(url, module_dir / "preprocessing.py")

if str(module_dir) not in sys.path:
    sys.path.insert(0, str(module_dir))

print("스크립트 준비 완료")
print("코드 버전:", REF)
```

### 함수 import

```python
from preprocessing import preprocess_data

# 실제 함수의 입력·출력 규격에 맞춰 호출합니다.
# X, y = preprocess_data(...)
```

### 사용 시 확인 사항

- 예시는 현재 공개 저장소를 기준으로 합니다.
- GitHub의 파일 경로와 함수 이름이 정확해야 합니다.
- 해당 스크립트가 다른 공용 모듈을 import하면 관련 파일도 가져와야 합니다.
- 필요한 외부 라이브러리는 공통 requirements에 맞춰 설치합니다.
- URL로 가져온 파일은 코드 실행용 사본이며, 수정해도 GitHub에 자동 반영되지 않습니다.
- 스크립트를 다시 다운로드해도 이미 import한 모듈은 자동 갱신되지 않습니다.
  코드 변경을 반영하려면 런타임을 다시 시작하고 준비 셀부터 실행하는 것이 가장 단순합니다.

## 6. 공용 스크립트 개발 규칙

- 파일을 import하는 것만으로 데이터 로딩이나 학습이 실행되지 않도록 작성합니다.
- 데이터 경로는 함수 인자로 전달하고 개인 경로를 코드에 고정하지 않습니다.
- 함수의 입력, 반환값, 필요한 컬럼을 docstring에 설명합니다.
- 전처리의 학습과 적용을 구분합니다.
- 결측치 대체·스케일링·특성 선택 등은 학습 데이터에서만 학습합니다.
- 학습된 전처리를 검증·테스트 데이터에 동일하게 적용합니다.
- 함수 사용법을 변경하면 해당 PR에 예시와 변경 내용을 적습니다.

## 7. 노트북·스크립트 저장

### 노트북

1. 팀원별로 본인 노트북을 사용합니다.
2. Colab의 `파일 → GitHub에 사본 저장`에서 Nefty 저장소를 선택합니다.
3. 본인의 `feature` 브랜치와 `notebooks/본인노트북.ipynb` 경로로 저장합니다.
4. GitHub에서 저장된 내용을 확인하고 PR을 생성합니다.

해당 저장 기능을 사용할 수 없다면 `.ipynb`를 다운로드하여
GitHub의 본인 브랜치에 업로드합니다.

### Python 스크립트

GitHub 웹 편집기 또는 로컬 Git 등을 사용해
본인의 `feature` 브랜치에 커밋합니다.

Colab의 GitHub 사본 저장은 해당 노트북을 저장하는 기능입니다.
Colab에서 별도로 수정한 `.py` 파일은 함께 올라가지 않습니다.

### PR 방향

- 개인 작업 통합: `base: develop` ← `compare: feature/이름-작업명`
- 최종 완성본 반영: `base: main` ← `compare: develop`

## 8. 공통 실험 규칙

- 같은 데이터 파일과 같은 학습·검증·테스트 분할을 사용합니다.
- 선택할 라벨과 데이터 구성은 데이터 담당자가 확정한 기준을 따릅니다.
- 정답 라벨과 정답을 드러내는 컬럼은 모델 입력에서 제외합니다.
- 각자 사용한 전처리·모델·하이퍼파라미터를 기록합니다.
- 모델 선택과 조정은 학습·검증 데이터로 진행합니다.
- 테스트 데이터는 최종 평가에 사용합니다.

### 평가 지표

- Macro F1
- 공격별 재현율
- 정상 트래픽 오탐률

정상 트래픽 오탐률은 실제 정상 기록 중 공격으로 잘못 분류한 비율입니다.

### 비교 실험 기록

- 데이터 및 분할 버전
- 사용한 코드의 커밋 SHA
- 라이브러리 버전
- 난수 시드
- 전처리·모델 설정
- 평가 결과

최종 성능 비교에서는 공통 코드의 기준 커밋을 고정합니다.
담당자별 전처리 모듈은 해당 커밋에 함께 포함하고,
각자 사용한 모듈과 함수를 기록합니다.

## 9. 파일 관리

GitHub에는 코드·노트북·문서와 작은 결과 요약을 저장합니다.

다음 파일은 Git에 올리지 않습니다.

- 원본 CSV와 대용량 가공 데이터
- PCAP 등 패킷 파일
- 학습된 모델 파일
- 비밀번호와 인증 토큰
- 개인정보가 포함된 파일·노트북 출력

데이터와 모델은 팀에서 정한 공유 저장소에서 관리합니다.
노트북을 저장하기 전에 불필요한 출력과 민감한 정보를 제거합니다.

## 10. 추후 확정 사항

- 사용할 데이터 파일과 공격 라벨
- 데이터 공유 위치
- 공통 학습·검증·테스트 분할
- 함수의 입력·출력 규격
- 팀원별 전처리·모델 담당
- 공통 라이브러리 버전
- 평가 코드와 결과 기록 양식
