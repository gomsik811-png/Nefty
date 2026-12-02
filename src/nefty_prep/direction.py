"""방향 비대칭 파생 특성 (명현 전처리 후보 `myeonghyun_direction`).

목표: 공격 유형을 놓치는 건수(특히 기준선에서 가장 많은 DDoS↔DoS 혼동)를 줄인다.

팀원 방식과의 차이
- 수성 `raw`/`baseline`: 원본 69개 특성을 그대로(또는 중앙값 대체·상수 제거·log1p) 사용. 파생 특성 없음.
- 원본 `down_up_ratio`는 송·수신 *패킷 수* 비율만 담는다.
- 이 후보는 공통 정리(inf → 결측, 대체 없음)는 `raw`와 같게 두고, 송신(fwd)·수신(bwd) 통계를 조합한
  파생 특성 5개만 추가한다. 핵심은 "송신 바이트 비중 − 송신 패킷 비중"으로, 송신 쪽 패킷이 상대적으로
  큰지(작은 패킷을 많이 보내는 flood인지, 큰 페이로드를 보내는지)를 패킷 수와 분리해 보여준다.

파생 특성 (모두 행 하나로만 계산, 학습할 값 없음 → 학습·서비스 추론에서 결과가 같다)
| 이름 | 계산 | 의미 |
| dir_fwd_byte_share | fwd_bytes / (fwd_bytes + bwd_bytes) | 송신 바이트 비중 |
| dir_byte_pkt_share_gap | 송신 바이트 비중 − 송신 패킷 비중 | > 0: 송신 패킷이 상대적으로 큼 |
| dir_mean_len_log_ratio | log1p(fwd_len_mean) − log1p(bwd_len_mean) | 방향별 평균 패킷 크기 차 |
| dir_iat_mean_log_ratio | log1p(fwd_iat_mean) − log1p(bwd_iat_mean) | 방향별 전송 간격 차 |
| dir_bwd_silent | 수신 패킷 0이면 1, 아니면 0 | 응답 없는 단방향 Flow |

계산할 수 없는 값(분모 0, 입력 결측·음수·inf)은 0으로 채우지 않고 결측(NaN/None)으로 둔다.
"없음"과 "0"을 구분하기 위해서이며, LightGBM과 sklearn(≥1.3) Decision Tree는 결측을 직접 처리한다.
"""

from __future__ import annotations

import math
from typing import Mapping

# 파생에 쓰는 원본 컬럼 (모두 RAW_FEATURES_V1에 포함)
FWD_PKTS, BWD_PKTS = "total_fwd_packets", "total_bwd_packets"
FWD_BYTES, BWD_BYTES = "total_length_fwd_packets", "total_length_bwd_packets"
FWD_LEN, BWD_LEN = "fwd_packet_length_mean", "bwd_packet_length_mean"
FWD_IAT, BWD_IAT = "fwd_iat_mean", "bwd_iat_mean"
DIRECTION_INPUTS: tuple[str, ...] = (FWD_PKTS, BWD_PKTS, FWD_BYTES, BWD_BYTES, FWD_LEN, BWD_LEN,
                                     FWD_IAT, BWD_IAT)

DIRECTION_FEATURES: tuple[str, ...] = (
    "dir_fwd_byte_share",
    "dir_byte_pkt_share_gap",
    "dir_mean_len_log_ratio",
    "dir_iat_mean_log_ratio",
    "dir_bwd_silent",
)


# ---------------------------------------------------------------- 순수 Python (서비스 1건 처리용)
def _num(value) -> float | None:
    """음수 아닌 유한한 숫자만 받는다. 그 외(결측·문자·inf·음수)는 None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x) or x < 0:
        return None
    return x


def _share(part: float | None, other: float | None) -> float | None:
    if part is None or other is None or part + other <= 0:
        return None
    return part / (part + other)


def _log_ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return math.log1p(a) - math.log1p(b)


def derive_record(record: Mapping) -> dict:
    """원본 레코드 1건(dict) → 파생 특성 dict. pandas 없이 동작한다 (서비스·테스트 기준 구현)."""
    pk_f, pk_b = _num(record.get(FWD_PKTS)), _num(record.get(BWD_PKTS))
    by_f, by_b = _num(record.get(FWD_BYTES)), _num(record.get(BWD_BYTES))
    pkt_share = _share(pk_f, pk_b)
    byte_share = _share(by_f, by_b)
    gap = None if pkt_share is None or byte_share is None else byte_share - pkt_share
    silent = None
    if pk_f is not None and pk_b is not None and pk_f + pk_b > 0:
        silent = 1.0 if pk_b == 0 else 0.0
    return {
        "dir_fwd_byte_share": byte_share,
        "dir_byte_pkt_share_gap": gap,
        "dir_mean_len_log_ratio": _log_ratio(_num(record.get(FWD_LEN)), _num(record.get(BWD_LEN))),
        "dir_iat_mean_log_ratio": _log_ratio(_num(record.get(FWD_IAT)), _num(record.get(BWD_IAT))),
        "dir_bwd_silent": silent,
    }


# ---------------------------------------------------------------- pandas (학습·배치 추론용)
def add_direction_features(df):
    """DataFrame에 파생 특성 5개를 계산해 새 DataFrame(파생 컬럼만)으로 돌려준다.

    `derive_record`와 같은 공식이다 (테스트에서 두 구현이 같은 값을 내는지 확인).
    """
    import numpy as np
    import pandas as pd

    def num(col):
        s = pd.to_numeric(df[col], errors="coerce").astype("float64")
        return s.where(np.isfinite(s) & (s >= 0))

    pk_f, pk_b, by_f, by_b = num(FWD_PKTS), num(BWD_PKTS), num(FWD_BYTES), num(BWD_BYTES)
    tot_p, tot_b = pk_f + pk_b, by_f + by_b
    pkt_share = pk_f / tot_p.where(tot_p > 0)
    byte_share = by_f / tot_b.where(tot_b > 0)
    silent = (pk_b == 0).astype("float64").where(tot_p > 0)  # tot_p가 NaN이어도 결측
    return pd.DataFrame({
        "dir_fwd_byte_share": byte_share,
        "dir_byte_pkt_share_gap": byte_share - pkt_share,
        "dir_mean_len_log_ratio": np.log1p(num(FWD_LEN)) - np.log1p(num(BWD_LEN)),
        "dir_iat_mean_log_ratio": np.log1p(num(FWD_IAT)) - np.log1p(num(BWD_IAT)),
        "dir_bwd_silent": silent,
    }, index=df.index)
