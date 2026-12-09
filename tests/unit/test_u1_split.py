"""U1 make_split: 같은 특성 행(그룹)이 split을 넘나들지 않는가."""

import numpy as np
import pandas as pd
import pytest

from dataset import CLASSES, make_split

GROUPS = 1000


def make_rows(groups_per_class: dict[str, int], seed: int = 0) -> pd.DataFrame:
    """그룹마다 1~3행. 같은 그룹의 행은 라벨이 같다."""
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[label] * n for label, n in groups_per_class.items()])
    sizes = rng.integers(1, 4, len(labels))
    group_id = np.repeat(np.arange(len(labels)), sizes)
    return pd.DataFrame({"row_id": np.arange(len(group_id)), "y": np.repeat(labels, sizes),
                         "group_id": group_id})


@pytest.fixture(scope="module")
def rows() -> pd.DataFrame:
    return make_rows({label: GROUPS // len(CLASSES) for label in CLASSES})


def split_of(rows: pd.DataFrame) -> pd.DataFrame:
    table = make_split(rows["row_id"].to_numpy(), rows["y"].to_numpy(), rows["group_id"].to_numpy())
    return table.assign(y=rows["y"].to_numpy())


def test_u1a_group_stays_in_one_split_and_ratio_is_70_15_15(rows):
    table = split_of(rows)
    assert (table.groupby("group_id")["split"].nunique() > 1).sum() == 0

    # split은 그룹 단위로 정해지므로 비율도 그룹 수로 잰다.
    groups = table.drop_duplicates("group_id")
    share = pd.crosstab(groups["y"], groups["split"], normalize="index")
    expected = {"train": 0.70, "valid": 0.15, "test": 0.15}
    for split, ratio in expected.items():
        assert (share[split] - ratio).abs().max() <= 0.02, share


def test_u1b_class_with_few_groups_goes_to_train():
    rows = make_rows({"Normal": 200, "DDoS": 200, "DoS": 200, "Reconnaissance": 200, "Mirai": 3})
    table = split_of(rows)
    mirai = table[table["y"] == "Mirai"]
    assert len(mirai) > 0
    assert set(mirai["split"]) == {"train"}


def test_u1c_same_input_gives_same_split(rows):
    first, second = split_of(rows), split_of(rows)
    assert first["split"].tolist() == second["split"].tolist()
