"""테스트용 예시 Flow 레코드 생성기 (표준 라이브러리만 사용). 실제 데이터 분포가 아니다."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from nefty_prep.columns import CLASSES, RAW_FEATURES_V1

# 클래스별 (송신 패킷, 수신 패킷, 송신 평균 크기, 수신 평균 크기) 대략값 — 방향 패턴만 흉내 낸다
_PATTERN = {
    "Normal": (12, 10, 300.0, 600.0),
    "DDoS": (40, 0, 60.0, 0.0),
    "DoS": (40, 2, 900.0, 60.0),
    "Reconnaissance": (2, 1, 60.0, 54.0),
    "Mirai": (30, 0, 512.0, 0.0),
}


def make_rows(n_per_class: int = 20, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows, row_id = [], 0
    for label in CLASSES:
        pf, pb, lf, lb = _PATTERN[label]
        for _ in range(n_per_class):
            r = {c: round(rng.uniform(0, 5), 3) for c in RAW_FEATURES_V1}
            fwd_p = max(1, int(pf * rng.uniform(0.7, 1.3)))
            bwd_p = int(pb * rng.uniform(0.7, 1.3))
            fwd_len = lf * rng.uniform(0.8, 1.2)
            bwd_len = lb * rng.uniform(0.8, 1.2) if bwd_p else 0.0
            r.update({
                "total_fwd_packets": fwd_p, "total_bwd_packets": bwd_p,
                "fwd_packet_length_mean": round(fwd_len, 2), "bwd_packet_length_mean": round(bwd_len, 2),
                "total_length_fwd_packets": round(fwd_p * fwd_len, 2),
                "total_length_bwd_packets": round(bwd_p * bwd_len, 2),
                "fwd_iat_mean": round(rng.uniform(0.001, 0.05), 5),
                "bwd_iat_mean": round(rng.uniform(0.001, 0.5), 5) if bwd_p > 1 else 0.0,
                # 메타 (모델 입력 금지)
                "row_id": row_id, "label_v1": label, "attack_group": label, "attack_type": f"{label}_x",
                "source_file": f"{label}_x.csv", "timestamp": f"2026-03-15T00:00:{row_id % 60:02d}",
                "src_ip": f"10.0.0.{row_id % 250}", "replay_order": row_id,
            })
            rows.append(r)
            row_id += 1
    return rows


def write_files(directory: Path, n_per_class: int = 20, seed: int = 0) -> tuple[Path, Path]:
    """통합 CSV와 공통 분할 CSV(train/valid/test = 60/20/20)를 만든다."""
    rows = make_rows(n_per_class, seed)
    merged, split = directory / "merged.csv", directory / "split.csv"
    cols = list(rows[0])
    with merged.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    rng = random.Random(seed + 1)
    with split.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "split"])
        for r in rows:
            u = rng.random()
            w.writerow([r["row_id"], "train" if u < 0.6 else "valid" if u < 0.8 else "test"])
    return merged, split
