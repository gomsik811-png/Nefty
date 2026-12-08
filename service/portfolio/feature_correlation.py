"""Measure how strongly each Flow feature tracks the five traffic types. Run it in Colab.

The introduction page shows the top features from the JSON this code writes. The
numbers must come from a Colab run on the team data, so the page shows a pending
notice until ``portfolio/feature_correlation.json`` exists.

Measures on the training split (one row per Flow; inf counts as missing and missing
values are skipped per column):

- ``eta``: correlation ratio between the feature and the 5-class label,
  sqrt(between-type sum of squares / total sum of squares), from 0 to 1.
- ``eta_rank``: the same on ranks, less sensitive to extreme values.
- ``r_attack``: Pearson r with the attack flag (Normal 0, any attack 1).
- ``by_type``: Pearson r with each one-vs-rest type flag.

In Colab, after the team setup cell (``src/`` on ``sys.path``), run
``result = run_in_colab()``. It loads split_v3 with the shared ``dataset.load_dataset``
and saves ``05. 모델링 저장/analysis/feature_correlation_split_v3.json`` on Drive.
"""

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["Normal", "DDoS", "DoS", "Reconnaissance", "Mirai"]


def _rounded(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), 4)


def correlation_ratio(values: np.ndarray, labels: np.ndarray, class_count: int) -> float | None:
    """Return eta for numeric values against integer class labels, or None for a constant column."""
    if len(values) == 0:
        return None
    centred = values - values.mean()
    total = float(np.dot(centred, centred))
    if total <= 0:
        return None
    counts = np.bincount(labels, minlength=class_count)
    sums = np.bincount(labels, weights=values, minlength=class_count)
    present = counts > 0
    means = sums[present] / counts[present]
    between = float(np.dot(counts[present], (means - values.mean()) ** 2))
    return math.sqrt(min(max(between / total, 0.0), 1.0))


def pearson(values: np.ndarray, flags: np.ndarray) -> float | None:
    """Return Pearson r between values and a 0/1 flag, or None when either side is constant."""
    flags = flags.astype("float64")
    if len(values) < 2 or values.std() == 0 or flags.std() == 0:
        return None
    return float(np.corrcoef(values, flags)[0, 1])


def correlation_table(X: pd.DataFrame, y, classes: list[str] = CLASSES) -> list[dict]:
    """Score every column of X against integer labels y (index into classes), strongest eta first."""
    all_labels = np.asarray(y).astype("int64")
    normal = classes.index("Normal")
    rows = []
    for column in X.columns:
        values = pd.to_numeric(X[column], errors="coerce").to_numpy(dtype="float64")
        usable = np.isfinite(values)
        values, labels = values[usable], all_labels[usable]
        ranks = pd.Series(values).rank(method="average").to_numpy()
        rows.append({
            "feature": str(column),
            "rows": int(usable.sum()),
            "eta": _rounded(correlation_ratio(values, labels, len(classes))),
            "eta_rank": _rounded(correlation_ratio(ranks, labels, len(classes))),
            "r_attack": _rounded(pearson(values, labels != normal)),
            "by_type": {name: _rounded(pearson(values, labels == index)) for index, name in enumerate(classes)},
        })
    rows.sort(key=lambda row: -1.0 if row["eta"] is None else row["eta"], reverse=True)
    return rows


def run_in_colab(split_version: str = "split_v3", output_name: str = "feature_correlation_split_v3.json") -> dict:
    """Load the team split with the shared loader, score the training rows and save the JSON on Drive."""
    import dataset  # the team loader in src/, put on sys.path by the setup cell

    dataset.SPLIT_VERSION = split_version
    data = dataset.load_dataset(preprocess="raw")
    rows = correlation_table(data.X_train, data.y_train, list(dataset.CLASSES))
    created = datetime.now().strftime("%Y-%m-%d %H:%M")
    result = {
        "generated_by": "feature_correlation.py",
        "source": f"Colab 실행 ({created}) · {split_version} train {len(data.y_train):,}행 · 특성 {len(rows)}개",
        "split_version": split_version,
        "rows": int(len(data.y_train)),
        "classes": list(dataset.CLASSES),
        "metric": "eta",
        "features": rows,
    }
    output = Path(data.info["drive_root"]) / dataset.MODEL_DIR / "analysis" / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"저장: {output}")
    print(f"{'순위':>3} {'특성':<26} {'eta':>7} {'eta_rank':>8} {'r_attack':>8}")
    for rank, row in enumerate(rows[:10], start=1):
        values = [f"{row[key]:.4f}" if row[key] is not None else "-" for key in ("eta", "eta_rank", "r_attack")]
        print(f"{rank:>3} {row['feature']:<26} {values[0]:>7} {values[1]:>8} {values[2]:>8}")
    return result
