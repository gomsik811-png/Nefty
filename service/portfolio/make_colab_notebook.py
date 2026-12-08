"""Write colab_feature_correlation.ipynb from feature_correlation.py.

Run ``python -m portfolio.make_colab_notebook`` from ``service/`` after editing
feature_correlation.py, so the Colab cell stays the same as the tested module.
"""

import json
from pathlib import Path

PORTFOLIO_ROOT = Path(__file__).resolve().parent
MODULE_PATH = PORTFOLIO_ROOT / "feature_correlation.py"
NOTEBOOK_PATH = PORTFOLIO_ROOT / "colab_feature_correlation.ipynb"

INTRO = """# 특성 69개와 공격 유형의 상관 (split_v3 학습 데이터)

`런타임 → 모두 실행` → Drive 권한 **허용**. 학습 노트북과 같은 `dataset.load_dataset`으로 split_v3 학습 데이터 1,747,183행을 읽습니다.

- 결과: Drive `05. 모델링 저장/analysis/feature_correlation_split_v3.json`
- 이 파일을 `service/portfolio/feature_correlation.json`으로 복사하면 소개 페이지의 **주요 컬럼** 장에 상위 5개가 표시됩니다.
- **2. 상관 계산 코드** 셀은 `service/portfolio/feature_correlation.py`와 같은 코드입니다. 파일을 고치면 `python -m portfolio.make_colab_notebook`으로 이 노트북을 다시 만드세요.
"""

SETUP = """REF = "develop"   # 공용 src/dataset.py를 가져올 브랜치 (split_v3 실행과 같은 로더)

from google.colab import drive
drive.mount("/content/drive")
!rm -rf /content/Nefty && git clone -q https://github.com/gomsik811-png/Nefty.git /content/Nefty
!git -C /content/Nefty checkout -q "{REF}"

import sys
sys.modules.pop("dataset", None)
if "/content/Nefty/src" not in sys.path:
    sys.path.insert(0, "/content/Nefty/src")
import dataset
print("✅ 팀 폴더:", dataset.find_drive_root())
"""


def _cell(kind: str, text: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def build_notebook() -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            _cell("markdown", INTRO),
            _cell("markdown", "## 1. 준비"),
            _cell("code", SETUP),
            _cell("markdown", "## 2. 상관 계산 코드 (`feature_correlation.py`)"),
            _cell("code", MODULE_PATH.read_text(encoding="utf-8")),
            _cell("markdown", "## 3. 실행 — 약 3~5분"),
            _cell("code", "result = run_in_colab()\n"),
        ],
    }


if __name__ == "__main__":
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(NOTEBOOK_PATH)
