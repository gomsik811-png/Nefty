# Nefty — 네트워크 공격 탐지 프로젝트

트래픽 데이터를 분석하고, 전처리·머신러닝 모델 조합에 따른
네트워크 공격 분류 성능을 비교하는 4인 팀 프로젝트입니다.

## 개발 환경

- Google Colab: 데이터 분석 및 모델 학습
- GitHub: 코드·노트북 공유, 변경 이력 관리, 코드 리뷰
- 데이터 공유 위치: 추후 확정

## 브랜치 운영

main
└── develop
    ├── feature/이름-작업명
    ├── feature/이름-작업명
    └── feature/이름-작업명

- main: 최종 검증된 완성본
- develop: 팀원들의 작업을 통합하고 검증하는 브랜치
- feature/*: 개인별 작업 브랜치

## 작업 순서

1. 최신 develop을 기준으로 feature/이름-작업명 브랜치를 생성합니다.
2. Colab에서 본인의 feature 브랜치를 가져와 작업합니다.
3. 작업 내용을 본인 feature 브랜치에 커밋합니다.
4. feature → develop 방향으로 Pull Request(PR)를 생성합니다.
5. 팀원 리뷰 후 develop에 병합합니다.
6. 다음 작업은 최신 develop에서 새 feature 브랜치를 만들어 진행합니다.
7. 프로젝트 완성 후 통합 검증을 거쳐 develop → main PR로 반영합니다.

main과 develop에는 직접 커밋하지 않고 PR로 변경 사항을 반영합니다.

## Colab 작업 방법

### 처음 시작할 때

아래 코드의 BRANCH를 GitHub에서 생성한 본인 브랜치로 변경합니다.
새 Colab 런타임에서 실행하는 코드입니다.

    import subprocess
    import os

    REPO_URL = "https://github.com/gomsik811-png/Nefty.git"
    BRANCH = "feature/본인이름-작업명"

    subprocess.run(
        ["git", "clone", "--branch", BRANCH, REPO_URL, "/content/Nefty"],
        check=True,
    )
    os.chdir("/content/Nefty")

이미 /content/Nefty 폴더가 있다면 다시 clone하지 않고,
변경 사항을 저장한 후 브랜치를 전환합니다.

### 노트북 저장

- Colab의 파일 → GitHub에 사본 저장을 사용합니다.
- 저장소는 Nefty, 브랜치는 본인의 feature 브랜치를 선택합니다.
- 노트북 경로는 notebooks/본인노트북.ipynb로 지정합니다.
- 저장 후 GitHub에서 변경 사항을 확인하고 PR을 생성합니다.
- PR 생성 시 base는 develop, compare는 본인의 feature 브랜치로 설정합니다.

### Python 스크립트 저장

Colab의 GitHub 사본 저장은 해당 노트북만 저장합니다.
별도로 수정한 .py 파일은 함께 저장되지 않습니다.

.py 파일은 GitHub 웹 편집기나 로컬 Git 등을 사용해
본인의 feature 브랜치에 별도로 커밋합니다.

## 파일 구성 예정

Nefty/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 00_colab_setup.ipynb
│   └── 팀원별_학습.ipynb
└── src/
    ├── __init__.py
    └── preprocessing.py

- notebooks/: 분석·학습·결과 확인용 노트북
- src/: 노트북에서 import해서 사용하는 Python 함수
- requirements.txt: 팀 공통 라이브러리 목록

전처리 함수의 이름과 입력·출력 형식은 담당자가 구현 전 합의합니다.
현재 폴더 구조는 계획이며, 구현하면서 추가합니다.

## 공통 실험 규칙

- 같은 데이터와 같은 학습·검증·테스트 분할을 사용합니다.
- 전처리는 학습 데이터에서만 학습합니다.
- 테스트 데이터는 최종 평가에 사용합니다.
- Macro F1, 공격별 재현율, 정상 트래픽 오탐률을 비교합니다.
- 사용한 전처리, 모델, 설정, 라이브러리 버전을 기록합니다.

## 협업 주의 사항

- 팀원별로 노트북을 분리하여 같은 파일의 동시 수정을 줄입니다.
- 공통 스크립트를 수정하면 PR에 변경 내용을 설명합니다.
- 원본 CSV와 학습 모델 등 대용량 파일은 Git에 올리지 않습니다.
- 인증 토큰, 비밀번호, 개인정보를 코드와 출력에 남기지 않습니다.
- 노트북의 불필요한 출력은 지운 뒤 저장합니다.
- Colab의 /content 파일은 런타임 종료 시 사라질 수 있으므로
  종료 전에 변경 사항을 저장합니다.
- git clone은 코드를 가져오는 작업이며, 변경 내용을 자동으로
  GitHub에 업로드하지 않습니다.

## 추후 확정 사항

- 데이터 파일과 사용할 공격 라벨
- 데이터 공유 위치와 공통 분할
- 팀원별 전처리·모델 담당
- 공통 평가 함수와 결과 기록 형식
