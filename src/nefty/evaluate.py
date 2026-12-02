"""팀 공통 평가 지표 (README §8, 기획 §11)."""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, recall_score

from . import config


def classification_metrics(y_true, proba) -> dict:
    """y_true(정수 id)와 확률 행렬(n, 5) → 지표 dict."""
    y_true = np.asarray(y_true)
    labels = list(range(len(config.CLASSES)))
    y_pred = np.asarray(proba).argmax(axis=1)
    normal = config.CLASS_TO_ID["Normal"]

    is_normal = y_true == normal
    normal_fpr = float((y_pred[is_normal] != normal).mean()) if is_normal.any() else None
    is_attack = ~is_normal
    attack_detect = float((y_pred[is_attack] != normal).mean()) if is_attack.any() else None

    per_class_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    onehot = np.eye(len(labels))[y_true]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "normal_fpr": normal_fpr,                       # 정상 → 공격 오탐률
        "attack_recall_binary": attack_detect,          # 공격을 공격(유형 무관)으로 잡은 비율
        "recall_per_class": {c: float(r) for c, r in zip(config.CLASSES, per_class_recall)},
        "log_loss": float(log_loss(y_true, proba, labels=labels)),
        "brier": float(((np.asarray(proba) - onehot) ** 2).sum(axis=1).mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classes": config.CLASSES,
    }


def latency_benchmark(model, X, batch_sizes=(1, 256), repeats: int = 200) -> dict:
    """원본 레코드 X(DataFrame)에 대한 전처리 포함 추론시간(ms)·처리량."""
    out = {}
    for bs in batch_sizes:
        times = []
        for i in range(repeats):
            start = (i * bs) % max(len(X) - bs, 1)
            batch = X.iloc[start:start + bs]
            t0 = time.perf_counter()
            model.predict_proba(batch)
            times.append((time.perf_counter() - t0) * 1000)
        times = np.array(times)
        out[f"batch_{bs}"] = {
            "mean_ms": float(times.mean()),
            "p95_ms": float(np.percentile(times, 95)),
            "throughput_rps": float(bs / (times.mean() / 1000)),
        }
    return out
