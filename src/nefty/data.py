"""원본 데이터 로드와 label-v1 매핑."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def extract_original(zip_path: str | Path, dest: str | Path = "/content/data",
                     member_filter: str = "IDS_Dataset/Original") -> list[Path]:
    """원본 zip에서 `member_filter` 경로의 CSV만 압축 해제하고 경로 목록을 돌려준다.

    Drive 원본은 건드리지 않고 Colab 임시 공간(dest)에만 푼다.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if member_filter in name and name.lower().endswith(".csv"):
                target = dest / name
                if not target.exists():
                    z.extract(name, dest)
                out.append(target)
    if not out:
        tops = sorted({n.split("/")[0] + ("/" + n.split("/")[1] if n.count("/") > 1 else "") for n in z.namelist()})
        raise FileNotFoundError(
            f"zip 안에 '{member_filter}' 경로의 CSV가 없습니다: {zip_path}\n"
            f"zip 상위 경로: {tops[:30]}\n→ 위 목록에서 Original CSV 경로를 찾아 member_filter로 넘기세요.")
    return sorted(out)


def find_raw_zip(raw_dir: str | Path, name_hint: str = "UIA-IOT-IDS") -> Path:
    """원본 폴더에서 데이터셋 zip을 찾는다 (파일명이 조금 달라도 찾도록)."""
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"원본 폴더가 없습니다: {raw_dir}")
    zips = sorted(p for p in raw_dir.glob("*.zip") if name_hint.lower() in p.name.lower()) or sorted(raw_dir.glob("*.zip"))
    if not zips:
        listing = [p.name for p in raw_dir.iterdir()][:30]
        raise FileNotFoundError(f"{raw_dir} 에 zip이 없습니다. 폴더 내용: {listing}")
    return zips[0]


def load_csvs(paths: list[Path], usecols=None) -> pd.DataFrame:
    """CSV 여러 개를 합쳐 로드한다. 숫자 컬럼은 float32로 줄여 메모리를 아낀다."""
    frames = []
    for p in paths:
        df = pd.read_csv(p, usecols=usecols, low_memory=False)
        df["source_file"] = Path(p).name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    num = df.select_dtypes(include="float64").columns
    df[num] = df[num].astype("float32")
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    return df


def map_labels(df: pd.DataFrame, group_column: str | None = None) -> pd.DataFrame:
    """공격 그룹 컬럼을 label-v1로 매핑하고, 매핑되지 않은 그룹의 행은 제외한다.

    반환 DataFrame에는 `label`(문자열), `y`(정수 id) 컬럼이 추가된다.
    """
    col = group_column or config.GROUP_COLUMN
    if col is None:
        raise ValueError("config.GROUP_COLUMN이 TBD입니다. 실제 그룹 컬럼명을 지정하세요.")
    key = df[col].astype(str).str.strip().str.lower()
    label = key.map(config.GROUP_TO_LABEL)
    kept = df.loc[label.notna()].copy()
    kept["label"] = label[label.notna()].values
    kept["y"] = kept["label"].map(config.CLASS_TO_ID).astype("int8")
    return kept


def label_report(df: pd.DataFrame, group_column: str | None = None) -> pd.DataFrame:
    """원본 그룹별 건수와 매핑 결과(포함/제외)를 표로 돌려준다. 매핑 확인용."""
    col = group_column or config.GROUP_COLUMN
    counts = df[col].astype(str).value_counts().rename("count").to_frame()
    counts["label_v1"] = counts.index.str.strip().str.lower().map(config.GROUP_TO_LABEL)
    counts["label_v1"] = counts["label_v1"].fillna("(제외)")
    return counts


def column_overview(df: pd.DataFrame, max_unique: int = 100) -> pd.DataFrame:
    """컬럼별 자료형·고유값 수·예시값. 라벨/그룹/메타 컬럼을 고를 때 본다.

    `label_candidate`는 고유값이 적은 문자열 컬럼(라벨·그룹일 가능성)이다.
    """
    rows = []
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=True)
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "n_unique": int(nun),
            "null_ratio": float(s.isna().mean()),
            "example": s.dropna().astype(str).head(3).tolist(),
            "label_candidate": (not pd.api.types.is_numeric_dtype(s)) and nun <= max_unique,
        })
    return pd.DataFrame(rows)


def non_feature_columns() -> list[str]:
    """특성으로 쓰지 않는 컬럼 목록 (라벨·그룹·메타·파이프라인 부가 컬럼)."""
    cols = list(config.META_COLUMNS)
    for c in (config.LABEL_COLUMN, config.GROUP_COLUMN, config.SPLIT_GROUP_COLUMN):
        if c:
            cols.append(c)
    return cols + ["row_id", "source_file", "label", "y"]
