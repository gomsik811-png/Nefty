"""재검증용 통계 도우미 (표준 라이브러리만 사용)."""

from __future__ import annotations

import math


def mcnemar_exact_p(b: int, c: int) -> float:
    """짝지은 두 분류기의 McNemar 정확 검정 양측 p값.

    b: 기준선만 틀리고 후보는 맞은 행 수, c: 기준선만 맞고 후보는 틀린 행 수.
    귀무가설: 두 전처리의 오분류 확률이 같다 (b, c ~ Binomial(b+c, 0.5)).
    """
    if b < 0 or c < 0:
        raise ValueError("b, c는 0 이상이어야 합니다")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = n * math.log(0.5)
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
                 for i in range(k + 1)]
    m = max(log_terms)
    tail = math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return min(1.0, 2.0 * tail)


def summarize_deltas(deltas: list[int]) -> dict:
    """반복별 놓친 건수 변화(후보 − 기준선) 요약. 음수가 개선."""
    if not deltas:
        return {"n": 0}
    n = len(deltas)
    mean = sum(deltas) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in deltas) / (n - 1)) if n > 1 else None
    return {"n": n, "mean": mean, "sd": sd, "min": min(deltas), "max": max(deltas),
            "improved": sum(d < 0 for d in deltas), "worse": sum(d > 0 for d in deltas)}
