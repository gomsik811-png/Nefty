"""팀 공통 학습/검증/시험 분할. 데이터 담당이 한 번 만들어 Drive에 저장하고 모두 같은 파일을 쓴다."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import config


def make_split(df: pd.DataFrame, valid_size: float = 0.15, test_size: float = 0.15,
               group_column: str | None = None, seed: int = config.SEED) -> pd.DataFrame:
    """row_id별 split(train/valid/test) 표를 만든다.

    group_column이 있으면 같은 세션이 서로 다른 분할에 섞이지 않게 그룹 단위로 나눈다.
    없으면 label 기준 층화 무작위 분할을 한다. 리샘플링은 여기서 하지 않는다(학습 단계에서 train에만).
    """
    group_column = group_column or config.SPLIT_GROUP_COLUMN
    ids, y = df["row_id"].values, df["y"].values
    holdout = valid_size + test_size
    if group_column:
        g = df[group_column].values
        tr_idx, ho_idx = next(GroupShuffleSplit(1, test_size=holdout, random_state=seed).split(ids, y, g))
        va_rel, te_rel = next(GroupShuffleSplit(1, test_size=test_size / holdout, random_state=seed)
                              .split(ho_idx, y[ho_idx], g[ho_idx]))
        va_idx, te_idx = ho_idx[va_rel], ho_idx[te_rel]
    else:
        tr_idx, ho_idx = train_test_split(range(len(ids)), test_size=holdout, stratify=y, random_state=seed)
        va_idx, te_idx = train_test_split(ho_idx, test_size=test_size / holdout, stratify=y[ho_idx],
                                          random_state=seed)
    out = pd.DataFrame({"row_id": ids, "split": "train"})
    out.loc[list(va_idx), "split"] = "valid"
    out.loc[list(te_idx), "split"] = "test"
    return out


def save_split(split: pd.DataFrame, splits_dir: str | Path, version: str = config.SPLIT_VERSION) -> Path:
    """분할을 Drive에 저장한다. 같은 버전 파일이 있으면 덮어쓰지 않는다."""
    path = Path(splits_dir) / f"{version}.csv"
    if path.exists():
        raise FileExistsError(f"{path} 가 이미 있습니다. 새 분할이면 버전을 올리세요.")
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(path, index=False)
    return path


def load_split(splits_dir: str | Path, version: str = config.SPLIT_VERSION) -> pd.DataFrame:
    return pd.read_csv(Path(splits_dir) / f"{version}.csv")


def apply_split(df: pd.DataFrame, split: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """df를 분할 표에 따라 {'train','valid','test'}로 나눈다."""
    merged = df.merge(split, on="row_id", how="inner", validate="one_to_one")
    return {s: merged[merged["split"] == s].drop(columns="split") for s in ("train", "valid", "test")}
