"""원본 데이터 로드와 label-v1 매핑."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", text.lower())


def _matches(path: str, tokens: list[str]) -> bool:
    p = _norm(path)
    return all(t in p for t in tokens)


def list_zip_tree(zip_path: str | Path, max_depth: int = 2, _prefix: str = "", _depth: int = 0) -> list[str]:
    """zip 안의 파일 목록(중첩 zip 안까지)을 '바깥.zip!/안쪽경로' 형태로 돌려준다. 진단용."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            out.append(_prefix + name)
            if name.lower().endswith(".zip") and _depth < max_depth:
                import io
                with z.open(name) as f:
                    inner = io.BytesIO(f.read())
                out += list_zip_tree(inner, max_depth, _prefix + name + "!/", _depth + 1)
    return out


def extract_original(zip_path: str | Path, dest: str | Path = "/content/data",
                     member_filter: str = "IDS_Dataset/Original", max_depth: int = 2,
                     _prefix: str = "", _depth: int = 0) -> list[Path]:
    """원본 zip에서 `member_filter`에 해당하는 CSV만 압축 해제하고 경로 목록을 돌려준다.

    - 경로 비교는 대소문자·공백·`_`·`-`를 무시한다 ('IDS_Dataset/Original' ≒ 'IDS Dataset/original').
    - zip 안에 zip이 들어 있으면(예: IDS_Dataset.zip) 그 안까지 찾아 들어간다.
      바깥 경로+안쪽 경로를 합쳐 비교하므로 'IDS_Dataset.zip' 안의 'Original/*.csv'도 찾는다.
    - Drive 원본은 건드리지 않고 Colab 임시 공간(dest)에만 푼다.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tokens = [_norm(t) for t in member_filter.split("/") if t]
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for name in names:
            if name.lower().endswith(".csv") and _matches(_prefix + name, tokens):
                target = dest / name
                if not target.exists():
                    z.extract(name, dest)
                out.append(target)
        if not out and _depth < max_depth:
            inner_zips = [n for n in names if n.lower().endswith(".zip")]
            # 필터 단어가 들어간 안쪽 zip을 먼저, 없으면 전부 확인
            first = [n for n in inner_zips if any(t in _norm(n) for t in tokens)]
            for name in first or inner_zips:
                inner_dir = dest / Path(name).stem
                inner_path = dest / name
                if not inner_path.exists():
                    z.extract(name, dest)
                found = extract_original(inner_path, inner_dir, member_filter, max_depth,
                                         _prefix + name + "!/", _depth + 1)
                out += found
                if found and first:
                    break
    if not out and _depth == 0:
        tree = list_zip_tree(zip_path, max_depth=max_depth)
        csv_like = [n for n in tree if n.lower().endswith((".csv", ".zip"))]
        raise FileNotFoundError(
            f"zip 안에서 '{member_filter}' 에 해당하는 CSV를 찾지 못했습니다: {zip_path}\n"
            f"zip 안의 csv/zip 파일 (최대 60개):\n  " + "\n  ".join(csv_like[:60]) +
            "\n→ 위 목록에서 Original CSV가 있는 경로의 폴더명을 0단계 ZIP_MEMBER_FILTER에 넣으세요.")
    return sorted(out)


META_ADDED = ["row_id", "attack_group", "attack_type", "source_file", "label_v1"]


def _copy_to_drive(src: Path, dst: Path, retries: int = 3) -> None:
    """Colab 임시 파일을 Drive로 복사한다.

    - Drive(FUSE)는 방금 쓴 파일의 시각 변경(copy2)을 지원하지 않으므로 내용만 복사한다.
    - 복사가 중간에 끊겨도 반쪽짜리 파일이 정식 이름으로 남지 않게 `.partial`로 쓴 뒤 이름을 바꾼다.
    """
    import os
    import shutil
    import time

    tmp = dst.with_name(dst.name + ".partial")
    for attempt in range(retries):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, tmp)
            try:
                os.replace(tmp, dst)
            except OSError:          # 이름 바꾸기가 안 되면 정식 이름으로 직접 복사
                shutil.copyfile(src, dst)
                tmp.unlink(missing_ok=True)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(5)


def build_merged_csv(csv_paths: list[Path], out_path: str | Path, chunksize: int = 200_000) -> dict:
    """Original CSV 여러 개를 하나의 CSV로 합친다 (파일 단위로 이어 써서 메모리를 적게 쓴다).

    추가 컬럼: row_id(전체 고유 번호), attack_group(폴더명), attack_type(파일명), source_file, label_v1.
    파일마다 컬럼이 다르면 전체 컬럼의 합집합으로 맞추고 없는 값은 빈칸으로 둔다.
    반환: 파일·그룹별 행 수와 컬럼 차이를 담은 정보 dict.
    """
    csv_paths = sorted(Path(p) for p in csv_paths)
    headers = {p: list(pd.read_csv(p, nrows=0).columns) for p in csv_paths}
    columns: list[str] = []
    for cols in headers.values():
        columns += [c for c in cols if c not in columns and c not in META_ADDED]
    out_cols = META_ADDED + columns

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_id, files, first = 0, [], True
    for i, p in enumerate(csv_paths, 1):
        n = 0
        for chunk in pd.read_csv(p, chunksize=chunksize, low_memory=False):
            chunk = chunk.reindex(columns=columns)
            chunk.insert(0, "label_v1", to_label(p.parent.name) or "")
            chunk.insert(0, "source_file", p.name)
            chunk.insert(0, "attack_type", p.stem)
            chunk.insert(0, "attack_group", p.parent.name)
            chunk.insert(0, "row_id", np.arange(row_id, row_id + len(chunk), dtype=np.int64))
            chunk[out_cols].to_csv(out_path, mode="w" if first else "a", header=first, index=False)
            first = False
            row_id += len(chunk)
            n += len(chunk)
        missing = [c for c in columns if c not in headers[p]]
        files.append({"file": f"{p.parent.name}/{p.name}", "group": p.parent.name, "rows": n,
                      "label_v1": to_label(p.parent.name) or "(제외)", "missing_columns": missing})
        print(f"  [{i}/{len(csv_paths)}] {p.parent.name}/{p.name}: {n:,}행" + (f" (없는 컬럼 {len(missing)}개)" if missing else ""))
    groups = (pd.DataFrame(files).groupby(["group", "label_v1"], as_index=False)
              .agg(files=("file", "count"), rows=("rows", "sum")).to_dict("records"))
    return {"total_rows": row_id, "n_files": len(csv_paths), "columns": out_cols,
            "groups": groups, "files": files}


def info_from_merged(path: str | Path, chunksize: int = 1_000_000) -> dict:
    """정보 파일이 없을 때 통합 CSV를 훑어 그룹·파일별 행 수를 다시 계산한다 (필요한 3개 컬럼만 읽음)."""
    path = Path(path)
    columns = list(pd.read_csv(path, nrows=0).columns)
    counts = None
    for chunk in pd.read_csv(path, usecols=["attack_group", "source_file", "label_v1"],
                             chunksize=chunksize, keep_default_na=False):
        c = chunk.groupby(["attack_group", "source_file", "label_v1"]).size()
        counts = c if counts is None else counts.add(c, fill_value=0)
    counts = counts.astype(int).reset_index(name="rows")
    counts["label_v1"] = counts["label_v1"].replace("", "(제외)")
    files = [{"file": f"{r.attack_group}/{r.source_file}", "group": r.attack_group, "rows": int(r.rows),
              "label_v1": r.label_v1, "missing_columns": []} for r in counts.itertuples()]
    groups = (counts.groupby(["attack_group", "label_v1"], as_index=False)
              .agg(files=("source_file", "count"), rows=("rows", "sum"))
              .rename(columns={"attack_group": "group"}).to_dict("records"))
    return {"total_rows": int(counts["rows"].sum()), "n_files": len(files), "columns": columns,
            "groups": groups, "files": files, "size_mb": round(path.stat().st_size / 1e6, 1),
            "note": "정보 파일이 없어 통합 CSV에서 다시 계산함 (파일별 누락 컬럼 정보 없음)"}


def ensure_merged(raw_dir: str | Path, out_dir: str | Path, name: str = "ids_original_merged.csv",
                  member_filter: str = "IDS_Dataset/Original", tmp_dir: str | Path = "/content",
                  zip_path: str | Path | None = None) -> tuple[Path, bool, dict]:
    """통합 CSV를 준비한다. **이미 있으면 절대 다시 만들지 않는다.**

    확인 순서
    1) Drive `<out_dir>/<name>` 이 있으면 그대로 사용 (정보 파일이 없으면 CSV에서 다시 계산해 저장 시도)
    2) Colab 임시 공간 `/content/<name>` 이 있으면(같은 세션에서 만든 것) Drive로 복사만 하고 사용
    3) 둘 다 없을 때만 원본 zip을 풀어 새로 만든다 (원본 zip은 수정하지 않음)
    반환: (Drive 통합 CSV 경로, 이번에 새로 만들었는지, 정보 dict)
    """
    import json
    import shutil
    from datetime import datetime

    out_dir, tmp_dir = Path(out_dir), Path(tmp_dir)
    info_name = f"{Path(name).stem}_info.json"
    merged, info_path = out_dir / name, out_dir / info_name
    local_merged, local_info = tmp_dir / name, tmp_dir / info_name

    def _save_info(info: dict) -> None:
        local_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            _copy_to_drive(local_info, info_path)
        except OSError as e:   # 정보 파일 저장 실패는 학습을 막지 않는다
            print("⚠️ 정보 파일을 Drive에 저장하지 못했습니다 (다음 실행 때 다시 계산):", e)

    # 1) Drive에 이미 있음 → 사용
    if merged.exists():
        print("✔ Drive에 통합 CSV가 있어 그대로 사용합니다:", merged)
        if info_path.exists():
            return merged, False, json.loads(info_path.read_text(encoding="utf-8"))
        print("  정보 파일이 없어 통합 CSV에서 행 수를 다시 계산합니다...")
        info = info_from_merged(merged)
        _save_info(info)
        return merged, False, info

    # 2) 이 세션의 임시 공간에 있음 → Drive로 복사만
    if local_merged.exists():
        print("✔ 이 세션에서 만든 통합 CSV를 Drive로 복사합니다:", local_merged)
        info = (json.loads(local_info.read_text(encoding="utf-8")) if local_info.exists()
                else info_from_merged(local_merged))
        _copy_to_drive(local_merged, merged)
        _save_info(info)
        return merged, False, info

    # 3) 어디에도 없음 → 새로 만든다
    print("통합 CSV가 없어 새로 만듭니다 (처음 한 번).")
    raw_dir = Path(raw_dir)
    zip_path = Path(zip_path) if zip_path else find_raw_zip(raw_dir)
    local_zip = tmp_dir / "raw.zip"
    print("원본 zip을 Colab 임시 공간으로 복사:", zip_path.name)
    shutil.copy(zip_path, local_zip)
    csvs = extract_original(local_zip, dest=tmp_dir / "data", member_filter=member_filter)
    print(f"Original CSV {len(csvs)}개를 하나로 합치는 중...")
    tmp_build = tmp_dir / (name + ".building")
    info = build_merged_csv(csvs, tmp_build)
    tmp_build.replace(local_merged)          # 병합이 끝까지 끝난 경우에만 정식 이름
    info.update({"source_zip": zip_path.name, "member_filter": member_filter,
                 "created_at": f"{datetime.now():%Y-%m-%d %H:%M}",
                 "size_mb": round(local_merged.stat().st_size / 1e6, 1)})
    print(f"Drive에 저장 중... ({info['size_mb']:,} MB)")
    _copy_to_drive(local_merged, merged)
    _save_info(info)
    return merged, True, info


def load_merged(path: str | Path, only_labeled: bool = True, chunksize: int = 500_000) -> pd.DataFrame:
    """통합 CSV를 읽는다. only_labeled=True면 label-v1 대상(5개 클래스) 행만 남긴다."""
    frames = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if only_labeled:
            chunk = chunk[chunk["label_v1"].notna() & (chunk["label_v1"] != "")].copy()
        f64 = chunk.select_dtypes(include="float64").columns
        chunk[f64] = chunk[f64].astype("float32")
        frames.append(chunk)
    return pd.concat(frames, ignore_index=True)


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
        p = Path(p)
        df = pd.read_csv(p, usecols=usecols, low_memory=False)
        df["source_file"] = p.name
        df["attack_group"] = p.parent.name     # 예: DDoS, Benign, Recon (Original/<그룹>/파일.csv)
        df["attack_type"] = p.stem             # 예: DDoS_ICMP_Flood
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    num = df.select_dtypes(include="float64").columns
    df[num] = df[num].astype("float32")
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    return df


def filter_csv_paths(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """폴더명(공격 그룹)이 label-v1로 매핑되는 CSV만 남긴다. 반환: (사용, 제외)."""
    used = [Path(p) for p in paths if to_label(Path(p).parent.name)]
    skipped = [Path(p) for p in paths if not to_label(Path(p).parent.name)]
    return used, skipped


def map_labels(df: pd.DataFrame, group_column: str | None = None) -> pd.DataFrame:
    """공격 그룹 컬럼을 label-v1로 매핑하고, 매핑되지 않은 그룹의 행은 제외한다.

    반환 DataFrame에는 `label`(문자열), `y`(정수 id) 컬럼이 추가된다.
    """
    col = group_column or config.GROUP_COLUMN
    if col is None:
        raise ValueError("config.GROUP_COLUMN이 TBD입니다. 실제 그룹 컬럼명을 지정하세요.")
    label = _map_series(df[col])
    kept = df.loc[label.notna()].copy()
    kept["label"] = label[label.notna()].values
    kept["y"] = kept["label"].map(config.CLASS_TO_ID).astype("int8")
    return kept


# 접두어 규칙: 정확히 일치하는 키가 없을 때 값의 앞부분으로 판단한다. 'ddos'를 'dos'보다 먼저 본다.
_PREFIX_RULES = [("ddos", "DDoS"), ("dos", "DoS"), ("recon", "Reconnaissance"), ("mirai", "Mirai"),
                 ("normal", "Normal"), ("benign", "Normal")]


def to_label(value) -> str | None:
    """원본 값 하나 → label-v1 (매핑 안 되면 None)."""
    key = str(value).strip().lower()
    if key in config.GROUP_TO_LABEL:
        return config.GROUP_TO_LABEL[key]
    norm = key.replace(" ", "").replace("-", "").replace("_", "")
    for prefix, label in _PREFIX_RULES:
        if norm.startswith(prefix):
            return label
    return None


def _map_series(s: pd.Series) -> pd.Series:
    uniques = s.astype(str).unique()
    table = {u: to_label(u) for u in uniques}
    return s.astype(str).map(table)


def label_report(df: pd.DataFrame, group_column: str | None = None) -> pd.DataFrame:
    """원본 그룹별 건수와 매핑 결과(포함/제외)를 표로 돌려준다. 매핑 확인용."""
    col = group_column or config.GROUP_COLUMN
    counts = df[col].astype(str).value_counts().rename("count").to_frame()
    counts["label_v1"] = [to_label(v) or "(제외)" for v in counts.index]
    return counts


def suggest_group_column(df: pd.DataFrame, max_unique: int = 200) -> tuple[str | None, pd.DataFrame]:
    """라벨 매핑이 가장 잘 되는 문자열 컬럼을 추천한다.

    매핑되는 행 비율이 가장 높은 컬럼, 같으면 고유값이 적은(상위 그룹일 가능성이 큰) 컬럼.
    반환: (추천 컬럼명 또는 None, 후보 비교표)
    """
    rows = []
    for c in df.columns:
        s = df[c]
        if c in ("row_id", "source_file", "label_v1", "label", "y") or pd.api.types.is_numeric_dtype(s):
            continue
        nun = s.nunique(dropna=True)
        if nun < 2 or nun > max_unique:
            continue
        mapped = _map_series(s)
        rows.append({"column": c, "n_unique": int(nun), "mapped_ratio": float(mapped.notna().mean()),
                     "n_classes": int(mapped.nunique())})
    table = pd.DataFrame(rows, columns=["column", "n_unique", "mapped_ratio", "n_classes"])
    if table.empty or table["mapped_ratio"].max() == 0:
        return None, table
    table = table.sort_values(["n_classes", "mapped_ratio", "n_unique"], ascending=[False, False, True])
    return table.iloc[0]["column"], table.reset_index(drop=True)


_META_PATTERNS = re.compile(
    r"(^|_)(ip|mac|port)$|^(src|dst)_(ip|mac|port)|first_seen|last_seen|timestamp|datetime|(^|_)time$|"
    r"(^|_)date$|(^|_)id$|flow_?id|session|unnamed|^index$",
    re.IGNORECASE,
)


def suggest_meta_columns(df: pd.DataFrame) -> list[str]:
    """이름으로 보아 식별자·주소·시각 정보인 컬럼(특성으로 쓰면 누수 위험)을 추천한다."""
    skip = {"row_id", "source_file", "attack_group", "attack_type", "label_v1", "label", "y"}
    return [c for c in df.columns if c not in skip and _META_PATTERNS.search(str(c))]


def find_leak_columns(df: pd.DataFrame, exclude=(), max_unique: int = 100) -> list[str]:
    """값 하나가 클래스 하나에만 대응하는 숫자 컬럼(라벨을 숫자로 담은 컬럼 등)을 찾는다.

    map_labels 이후(`y` 컬럼 존재)에 호출한다.
    """
    out = []
    for c in df.columns:
        if c in set(exclude) | {"row_id", "y"} or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        nun = df[c].nunique(dropna=True)
        if 2 <= nun <= max_unique and df.groupby(c, observed=True)["y"].nunique().max() == 1 \
                and df["y"].nunique() > 1:
            out.append(c)
    return out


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
    return cols + ["row_id", "source_file", "attack_group", "attack_type", "label_v1", "label", "y"]
