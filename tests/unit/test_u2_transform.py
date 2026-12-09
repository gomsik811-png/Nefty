"""U2 transform: 69개 특성이 학습 때와 같은 순서·자료형으로 들어가는가."""

import numpy as np
import pytest

from dataset import transform


def test_u2a_column_order_follows_preprocess_and_meta_is_dropped(prep_0746, features, demo_frame):
    shuffled = list(np.random.default_rng(0).permutation(features))
    assert shuffled != features
    batch = demo_frame.head(3)[shuffled].assign(src_ip="10.0.0.1", replay_order=[1, 2, 3])

    out = transform(batch, prep_0746)

    assert out.columns.tolist() == features
    assert "src_ip" not in out and "replay_order" not in out
    assert (out.dtypes == np.float32).all()


def test_u2b_inf_becomes_missing_and_other_values_stay(prep_0746, demo_frame):
    batch = demo_frame.head(1).copy()
    batch["Rate"] = np.inf
    batch["Srate"] = -np.inf

    out = transform(batch, prep_0746)

    assert out[["Rate", "Srate"]].isna().all(axis=None)
    assert not np.isinf(out.to_numpy()).any()
    rest = [c for c in prep_0746["features"] if c not in ("Rate", "Srate")]
    expected = demo_frame.head(1)[rest].astype("float32").to_numpy()
    np.testing.assert_array_equal(out[rest].to_numpy(), expected)


def test_u2c_missing_feature_raises(prep_0746, demo_frame):
    batch = demo_frame.head(3).drop(columns=["Rate"])
    with pytest.raises(KeyError, match="MISSING_FEATURE"):
        transform(batch, prep_0746)
