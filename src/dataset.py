"""Nefty 데이터셋 — 원본 zip부터 전처리까지 한 파일에서 처리한다.

    from dataset import load_dataset
    ds = load_dataset(preprocess="raw")
    ds.X_train, ds.y_train, ds.X_valid, ds.y_valid, ds.X_test, ds.y_test

처리 순서: ② 통합 CSV 확보 → ③ 라벨·컬럼 정리 → ④ 공통 분할 → ⑤ 전처리(train으로만 fit)
전처리 추가: ⑤ 구역에 `fit_<이름>(X_train) -> 상태 dict` 함수를 쓰고 PREPROCESSORS에 등록한다.
import만으로는 아무것도 실행되지 않는다.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import unicodedata
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================================
# ① 설정 — 바꾸면 팀에 공지하고 버전을 올린다 (IO_SCHEMA §④)
# ============================================================================
SEED = 42
LABEL_VERSION = "label-v1"
CLASSES = ["Normal", "DDoS", "DoS", "Reconnaissance", "Mirai"]   # 모델 출력 확률의 열 순서
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
SPLIT_VERSION = "split_v2"   # v1: 행 단위 층화 무작위 (중복 누수로 폐기, docs EVAL_SELECTION §2)

# CSV 폴더명(Original/<그룹>/) 앞부분 → label-v1. 'ddos'를 'dos'보다 먼저 본다. 나머지 그룹은 제외.
LABEL_RULES = [("ddos", "DDoS"), ("dos", "DoS"), ("recon", "Reconnaissance"), ("mirai", "Mirai"),
               ("normal", "Normal"), ("benign", "Normal")]

TEAM_FOLDER_NAME = "04. 2조 작업 파일"
TEAM_FOLDER_ID = "1WDBKCtnkzO5UDSBy7nmVO9BvgrQlg401"
RAW_DIR = "02. 원본 데이터 파일"
PREP_DIR = "03. 데이터 전처리 소스 및 결과 파일"
MODEL_DIR = "05. 모델링 저장"
MERGED_NAME = "ids_original_merged.csv"
ZIP_MEMBER_FILTER = "IDS_Dataset/Original"

# 통합 CSV를 만들 때 붙이는 컬럼 (특성 아님)
ADDED_COLUMNS = ["row_id", "attack_group", "attack_type", "source_file", "label_v1"]
# 이름으로 보아 식별자·주소·시각인 컬럼 (특성으로 쓰면 누수 위험)
META_PATTERN = re.compile(
    r"(^|_)(ip|mac|port)$|^(src|dst)_(ip|mac|port)|first_seen|last_seen|timestamp|datetime|(^|_)time$|"
    r"(^|_)date$|(^|_)id$|flow_?id|session|unnamed|^index$", re.IGNORECASE)


def to_label(group: str) -> str | None:
    """CSV 폴더명 → label-v1 (대상이 아니면 None)."""
    key = re.sub(r"[\s_\-]+", "", str(group).lower())
    return next((label for prefix, label in LABEL_RULES if key.startswith(prefix)), None)


def find_drive_root(mount: str | Path = "/content/drive", max_depth: int = 4) -> Path:
    """마운트된 Drive에서 팀 폴더를 찾는다 (공유 바로가기 → 내 드라이브 하위 폴더 순)."""
    base, target = Path(mount), unicodedata.normalize("NFC", TEAM_FOLDER_NAME)
    by_id = base / ".shortcut-targets-by-id" / TEAM_FOLDER_ID
    if by_id.is_dir():
        return next((c for c in by_id.iterdir() if unicodedata.normalize("NFC", c.name) == target), by_id)
    my = base / "MyDrive"
    for dirpath, dirnames, _ in os.walk(my):
        for d in dirnames:
            if unicodedata.normalize("NFC", d) == target:
                return Path(dirpath) / d
        if len(Path(dirpath).parts) - len(my.parts) >= max_depth:
            dirnames[:] = []
    raise FileNotFoundError(f"Drive에서 '{TEAM_FOLDER_NAME}' 폴더를 찾지 못했습니다. 공유받은 폴더라면 "
                            "Drive 웹에서 '바로가기 추가 → 내 드라이브'를 하거나 drive_root에 실제 경로를 넣으세요.")


def drive_paths(drive_root: str | Path) -> dict[str, Path]:
    root = Path(drive_root)
    return {"root": root, "raw": root / RAW_DIR, "merged": root / PREP_DIR / "merged",
            "splits": root / PREP_DIR / "splits", "runs": root / MODEL_DIR / "runs"}


# ============================================================================
# ② 원본 zip → 통합 CSV (Drive에 있으면 절대 다시 만들지 않는다)
# ============================================================================
def _norm(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", text.lower())


def _extract_csvs(zip_path: Path, dest: Path, member_filter: str, _prefix: str = "", _depth: int = 0) -> list[Path]:
    """zip(안쪽 zip 포함)에서 member_filter 경로의 CSV만 dest에 푼다. 경로 비교는 대소문자·공백·_·- 무시."""
    dest.mkdir(parents=True, exist_ok=True)
    tokens = [_norm(t) for t in member_filter.split("/") if t]
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for name in names:
            if name.lower().endswith(".csv") and all(t in _norm(_prefix + name) for t in tokens):
                if not (dest / name).exists():
                    z.extract(name, dest)
                out.append(dest / name)
        if not out and _depth < 2:
            inner = [n for n in names if n.lower().endswith(".zip")]
            for name in [n for n in inner if any(t in _norm(n) for t in tokens)] or inner:
                if not (dest / name).exists():
                    z.extract(name, dest)
                out += _extract_csvs(dest / name, dest / Path(name).stem, member_filter,
                                     _prefix + name + "!/", _depth + 1)
                if out:
                    break
    if not out and _depth == 0:
        with zipfile.ZipFile(zip_path) as z:
            listing = [n for n in z.namelist() if n.lower().endswith((".csv", ".zip"))][:60]
        raise FileNotFoundError(f"zip 안에서 '{member_filter}' CSV를 찾지 못했습니다: {zip_path}\n  "
                                + "\n  ".join(listing))
    return sorted(out)


def _copy_to_drive(src: Path, dst: Path, retries: int = 3) -> None:
    """Drive(FUSE)로 복사한다. 내용만 복사(copy2 불가)하고, `.partial`로 쓴 뒤 이름을 바꿔 반쪽 파일을 막는다."""
    tmp = dst.with_name(dst.name + ".partial")
    for attempt in range(retries):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, tmp)
            try:
                os.replace(tmp, dst)
            except OSError:
                shutil.copyfile(src, dst)
                tmp.unlink(missing_ok=True)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(5)


def _build_merged(csv_paths: list[Path], out_path: Path, chunksize: int = 200_000) -> dict:
    """CSV 여러 개를 하나로 이어 쓴다. 컬럼은 합집합, 없는 값은 빈칸. 반환: 그룹·파일별 행 수."""
    csv_paths = sorted(csv_paths)
    headers = {p: list(pd.read_csv(p, nrows=0).columns) for p in csv_paths}
    columns: list[str] = []
    for cols in headers.values():
        columns += [c for c in cols if c not in columns and c not in ADDED_COLUMNS]
    row_id, files, first = 0, [], True
    for i, p in enumerate(csv_paths, 1):
        n = 0
        for chunk in pd.read_csv(p, chunksize=chunksize, low_memory=False):
            chunk = chunk.reindex(columns=columns)
            added = pd.DataFrame({"row_id": np.arange(row_id, row_id + len(chunk), dtype=np.int64),
                                  "attack_group": p.parent.name, "attack_type": p.stem,
                                  "source_file": p.name, "label_v1": to_label(p.parent.name) or ""},
                                 index=chunk.index)
            pd.concat([added, chunk], axis=1).to_csv(out_path, mode="w" if first else "a", header=first, index=False)
            first, row_id, n = False, row_id + len(chunk), n + len(chunk)
        files.append({"group": p.parent.name, "file": p.name, "rows": n,
                      "label_v1": to_label(p.parent.name) or "(제외)",
                      "missing_columns": [c for c in columns if c not in headers[p]]})
        print(f"  [{i}/{len(csv_paths)}] {p.parent.name}/{p.name}: {n:,}행")
    return {"total_rows": row_id, "n_files": len(files), "columns": ADDED_COLUMNS + columns,
            "groups": _group_table(pd.DataFrame(files)), "files": files}


def _group_table(files: pd.DataFrame) -> list[dict]:
    return (files.groupby(["group", "label_v1"], as_index=False)
            .agg(files=("file", "count"), rows=("rows", "sum")).to_dict("records"))


def _info_from_merged(path: Path) -> dict:
    """정보 파일이 없을 때 통합 CSV의 3개 컬럼만 읽어 그룹·파일별 행 수를 다시 센다."""
    counts = None
    for chunk in pd.read_csv(path, usecols=["attack_group", "source_file", "label_v1"],
                             chunksize=1_000_000, keep_default_na=False):
        c = chunk.groupby(["attack_group", "source_file", "label_v1"]).size()
        counts = c if counts is None else counts.add(c, fill_value=0)
    files = counts.astype(int).reset_index(name="rows").rename(
        columns={"attack_group": "group", "source_file": "file"})
    files["label_v1"] = files["label_v1"].replace("", "(제외)")
    return {"total_rows": int(files["rows"].sum()), "n_files": len(files),
            "columns": list(pd.read_csv(path, nrows=0).columns), "groups": _group_table(files),
            "files": files.to_dict("records"), "note": "통합 CSV에서 다시 계산함"}


def find_raw_zip(raw_dir: Path) -> Path:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"원본 폴더가 없습니다: {raw_dir}")
    zips = sorted(p for p in raw_dir.glob("*.zip") if "uia-iot-ids" in p.name.lower()) or sorted(raw_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"{raw_dir} 에 zip이 없습니다: {[p.name for p in raw_dir.iterdir()][:30]}")
    return zips[0]


def ensure_merged(paths: dict[str, Path], tmp_dir: str | Path = "/content") -> tuple[Path, bool, dict]:
    """통합 CSV를 준비한다. ① Drive에 있으면 사용 → ② 이 세션 /content에 있으면 Drive로 복사 → ③ 없을 때만 zip에서 생성.

    반환: (Drive 통합 CSV 경로, 이번에 새로 만들었는지, 정보 dict)
    """
    tmp_dir = Path(tmp_dir)
    merged, info_path = paths["merged"] / MERGED_NAME, paths["merged"] / f"{Path(MERGED_NAME).stem}_info.json"
    local, local_info = tmp_dir / MERGED_NAME, tmp_dir / info_path.name

    def save_info(info: dict) -> dict:
        local_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            _copy_to_drive(local_info, info_path)
        except OSError as e:      # 정보 파일 저장 실패는 학습을 막지 않는다
            print("⚠️ 정보 파일을 Drive에 저장하지 못했습니다 (다음 실행 때 다시 계산):", e)
        return info

    if merged.exists():
        print("✔ Drive의 통합 CSV를 사용합니다:", merged)
        if info_path.exists():
            return merged, False, json.loads(info_path.read_text(encoding="utf-8"))
        return merged, False, save_info(_info_from_merged(merged))

    if local.exists():
        print("✔ 이 세션에서 만든 통합 CSV를 Drive로 복사합니다")
        info = json.loads(local_info.read_text(encoding="utf-8")) if local_info.exists() else _info_from_merged(local)
        _copy_to_drive(local, merged)
        return merged, False, save_info(info)

    print("통합 CSV가 없어 원본 zip에서 새로 만듭니다 (처음 한 번).")
    zip_path = find_raw_zip(paths["raw"])
    local_zip = tmp_dir / "raw.zip"
    shutil.copyfile(zip_path, local_zip)
    csvs = _extract_csvs(local_zip, tmp_dir / "data", ZIP_MEMBER_FILTER)
    building = tmp_dir / (MERGED_NAME + ".building")
    info = _build_merged(csvs, building)
    building.replace(local)                       # 병합이 끝까지 끝난 경우에만 정식 이름
    info.update({"source_zip": zip_path.name, "created_at": f"{datetime.now():%Y-%m-%d %H:%M}",
                 "size_mb": round(local.stat().st_size / 1e6, 1)})
    print(f"Drive에 저장 중... ({info['size_mb']:,} MB)")
    _copy_to_drive(local, merged)
    return merged, True, save_info(info)


# ============================================================================
# ③ 라벨·컬럼 정리
# ============================================================================
def read_labeled(path: Path, chunksize: int = 500_000) -> pd.DataFrame:
    """통합 CSV에서 label-v1 대상(5개 클래스) 행만 읽는다. float64는 float32로 줄인다."""
    frames = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        chunk = chunk[chunk["label_v1"].isin(CLASSES)].copy()
        f64 = chunk.select_dtypes(include="float64").columns
        chunk[f64] = chunk[f64].astype("float32")
        frames.append(chunk)
    return pd.concat(frames, ignore_index=True)


def meta_columns(columns) -> list[str]:
    return [c for c in columns if c not in ADDED_COLUMNS and META_PATTERN.search(str(c))]


def leak_columns(df: pd.DataFrame, y: pd.Series, exclude=(), max_unique: int = 100) -> list[str]:
    """값 하나가 클래스 하나에만 대응하는 숫자 컬럼(정답을 숫자로 담은 컬럼 등)."""
    out = []
    for c in df.columns:
        if c in exclude or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if 2 <= df[c].nunique(dropna=True) <= max_unique and y.groupby(df[c]).nunique().max() == 1:
            out.append(c)
    return out


# ============================================================================
# ④ 공통 분할 (row_id 기준, Drive에 한 번 저장하고 모두 같은 파일을 쓴다)
#    split_v2: 원본 행은 지우지 않고, 특성 값이 완전히 같은 행을 한 그룹으로 묶어 그룹 단위로 나눈다.
#    이유: 원본 정상 센서 파일에 같은 행이 약 33% 있어, 행 단위 무작위 분할(split_v1)에서는
#    복사본이 train과 valid/test에 나뉘어 Normal FPR이 부풀려진다. (docs EVAL_SELECTION §2)
# ============================================================================
SPLIT_NAMES = ["train", "valid", "test"]
MIN_STRATUM_GROUPS = 10   # 그룹 수가 이보다 적은 층은 층화하지 않고 train에 넣는다


def group_keys(X: pd.DataFrame) -> np.ndarray:
    """특성 값이 완전히 같은 행에 같은 키(uint64)를 준다. inf·결측은 결측 하나로, -0.0은 0.0으로 본다."""
    X = X.replace([np.inf, -np.inf], np.nan).astype("float32") + np.float32(0.0)
    X = X.mask(X.isna())   # 결측의 비트 표현을 하나로 맞춘다
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def make_split(row_id: np.ndarray, y: np.ndarray, group_id: np.ndarray,
               valid_size: float = 0.15, test_size: float = 0.15) -> pd.DataFrame:
    """그룹 단위 층화 분할 표(row_id, split, group_id). 같은 그룹은 항상 같은 split에 들어간다.

    층 = 그룹의 라벨 (그룹 안 라벨이 둘 이상이면 'mixed'). 리샘플링은 여기서 하지 않는다.
    """
    from sklearn.model_selection import train_test_split
    rows = pd.DataFrame({"row_id": row_id, "y": y, "group_id": group_id})
    groups = rows.groupby("group_id")["y"].agg(["first", "nunique"])
    groups["stratum"] = np.where(groups["nunique"] > 1, "mixed", groups["first"].astype(str))
    counts = groups["stratum"].value_counts()
    rare = groups["stratum"].isin(counts[counts < MIN_STRATUM_GROUPS].index)

    assign = pd.Series("train", index=groups.index)
    strat = groups.loc[~rare]
    holdout = valid_size + test_size
    tr, ho = train_test_split(strat.index, test_size=holdout, stratify=strat["stratum"], random_state=SEED)
    va, te = train_test_split(ho, test_size=test_size / holdout, stratify=strat.loc[ho, "stratum"],
                              random_state=SEED)
    assign.loc[va], assign.loc[te] = "valid", "test"
    return pd.DataFrame({"row_id": rows["row_id"], "split": rows["group_id"].map(assign).values,
                         "group_id": rows["group_id"]})


def split_report(table: pd.DataFrame, y: np.ndarray) -> dict:
    """분할 검증·기록용 요약: 그룹 수, 중복 그룹, 라벨 충돌 그룹, split을 넘나드는 그룹 수."""
    t = table.assign(y=np.asarray(y))
    g = t.groupby("group_id").agg(size=("y", "size"), labels=("y", "nunique"), splits=("split", "nunique"))
    dup, mixed = g[g["size"] > 1], g[g["labels"] > 1]
    return {"rows": int(len(t)), "groups": int(len(g)),
            "dup_groups": int(len(dup)), "dup_group_rows": int(dup["size"].sum()),
            "dup_extra_rows": int((dup["size"] - 1).sum()),
            "mixed_groups": int(len(mixed)), "mixed_group_rows": int(mixed["size"].sum()),
            "groups_across_splits": int((g["splits"] > 1).sum()),
            "class_share": {s: {CLASSES[int(k)]: round(float(v), 4) for k, v in
                                t.loc[t["split"] == s, "y"].value_counts(normalize=True).sort_index().items()}
                            for s in SPLIT_NAMES}}


def load_or_make_split(df: pd.DataFrame, y: pd.Series, key_cols: list[str],
                       splits_dir: Path) -> tuple[pd.Series, str, dict]:
    """각 행의 분할 이름(train/valid/test), 설명, 검증 요약을 돌려준다. 파일이 없을 때만 새로 만든다."""
    path = splits_dir / f"{SPLIT_VERSION}.csv"
    if path.exists():
        table, how = pd.read_csv(path, dtype={"group_id": "uint64"}), "Drive의 공통 분할을 불러왔다"
    else:
        table = make_split(df["row_id"].values, y.values, group_keys(df[key_cols]))
        splits_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        how = (f"공통 분할을 새로 만들어 Drive에 저장했다 (특성 {len(key_cols)}개가 같은 행을 묶은 "
               "그룹 단위 층화, 70/15/15)")
    table = table.set_index("row_id")
    split = df["row_id"].map(table["split"])
    if split.isna().any():
        raise ValueError(f"분할 파일에 없는 행이 {split.isna().sum():,}개 있습니다. 데이터가 바뀌었다면 SPLIT_VERSION을 올리세요.")
    report = split_report(pd.DataFrame({"split": split.values,
                                        "group_id": df["row_id"].map(table["group_id"]).values}), y.values)
    if report["groups_across_splits"]:
        raise ValueError(f"두 split 이상에 걸친 그룹이 {report['groups_across_splits']:,}개 있습니다. 분할 파일을 확인하세요.")
    return split, how, report


# ============================================================================
# ⑤ 전처리 — fit 함수는 train만 보고 "상태 dict"를 만들고, transform이 그 상태대로 변환한다.
#    상태 dict는 JSON으로 저장되어 서비스에서도 같은 transform을 쓴다.
#    새 전처리: fit_<이름>(X_train, **옵션) -> {"features": [...], 선택 키...} 를 쓰고 PREPROCESSORS에 등록.
#    transform이 아는 선택 키: "fill"(컬럼→대체값), "log1p"(컬럼 목록). 새 변환이 필요하면 transform에 키를 추가한다.
# ============================================================================
def _numeric(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


def fit_raw(X: pd.DataFrame) -> dict:
    """가공 없음: 숫자 컬럼 그대로 (inf만 결측 처리). 기준선 비교용."""
    return {"features": _numeric(X), "description": "숫자 원본 컬럼 그대로, inf만 결측 처리"}


def fit_baseline(X: pd.DataFrame, log1p: bool = False) -> dict:
    """inf→결측, train 중앙값으로 결측 대체, 상수 컬럼 제거, (선택) 음수 없는 컬럼 log1p."""
    X = X[_numeric(X)].replace([np.inf, -np.inf], np.nan)
    nunique = X.nunique(dropna=True)
    feats = [c for c in X.columns if nunique[c] > 1]
    med = X[feats].median()
    return {"features": feats,
            "fill": {c: float(v) for c, v in med.items() if pd.notna(v)},
            "log1p": [c for c in feats if X[c].min() >= 0] if log1p else [],
            "description": "중앙값 대체, 상수 컬럼 제거" + (", log1p" if log1p else "")}


PREPROCESSORS = {"raw": fit_raw, "baseline": fit_baseline}


def transform(X: pd.DataFrame, prep: dict) -> pd.DataFrame:
    """원본 레코드 → 모델 입력. 학습·평가·서비스가 모두 이 함수를 쓴다."""
    missing = [c for c in prep["features"] if c not in X.columns]
    if missing:
        raise KeyError(f"MISSING_FEATURE: {missing[:10]}")
    X = X[prep["features"]].replace([np.inf, -np.inf], np.nan)
    if prep.get("fill"):
        X = X.fillna(prep["fill"])
    if prep.get("log1p"):
        X[prep["log1p"]] = np.log1p(X[prep["log1p"]].clip(lower=0))
    return X.astype("float32")


# ============================================================================
# ⑥ load_dataset — 위 단계를 순서대로 호출한다
# ============================================================================
@dataclass
class Dataset:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_valid: pd.DataFrame
    y_valid: np.ndarray
    X_test: pd.DataFrame          # 최종 모델 확정 후 1회만 사용
    y_test: np.ndarray
    prep: dict                    # 전처리 상태 (transform에 넘기는 값, 모델과 함께 저장)
    raw_sample: pd.DataFrame      # valid 원본 레코드 일부 (추론시간 측정·서비스 출력 확인용)
    info: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return self.prep["features"]

    @property
    def steps(self) -> list[str]:
        return self.info["steps"]


def load_dataset(drive_root: str | Path = "auto", preprocess: str = "raw", preprocess_params: dict | None = None,
                 sample_per_class: int | None = None, drop_columns: list[str] | None = None) -> Dataset:
    """원본 → 통합 CSV → 라벨 → 분할 → 전처리까지 한 번에 처리해 학습용 데이터셋을 돌려준다.

    preprocess: PREPROCESSORS의 이름 ("raw", "baseline" …)
    sample_per_class: train에서 클래스별 최대 건수 (None = 전체)
    drop_columns: 자동 탐지 외에 특성에서 더 뺄 컬럼
    """
    if preprocess not in PREPROCESSORS:
        raise KeyError(f"등록되지 않은 전처리: {preprocess}. 사용 가능: {list(PREPROCESSORS)}")
    steps: list[str] = []
    root = find_drive_root() if str(drive_root) == "auto" else Path(drive_root)
    paths = drive_paths(root)

    # ② 통합 CSV
    merged, newly, merge_info = ensure_merged(paths)
    steps.append(f"데이터 준비: 원본 zip의 Original CSV {merge_info['n_files']}개를 하나로 합쳐 Drive `merged/{MERGED_NAME}`에 저장했다."
                 if newly else f"데이터 준비: Drive `merged/{MERGED_NAME}`의 기존 통합 CSV를 사용했다.")
    df = read_labeled(merged)
    excluded = sorted({g["group"] for g in merge_info["groups"] if g["label_v1"] == "(제외)"})
    steps.append(f"데이터 로드: 통합 CSV {merge_info['total_rows']:,}행 중 5개 클래스 대상 {len(df):,}행 × {df.shape[1]}열을 읽었다"
                 + (f" (제외 그룹: {', '.join(excluded)})." if excluded else "."))

    # ③ 라벨·컬럼
    y = df["label_v1"].map(CLASS_TO_ID).astype("int8")
    label_counts = df["label_v1"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()
    if min(label_counts.values()) == 0:
        raise ValueError(f"5개 클래스 중 비어 있는 클래스가 있습니다: {label_counts}")
    meta = meta_columns(df.columns) + [c for c in (drop_columns or []) if c in df.columns]
    leaks = leak_columns(df, y, exclude=set(ADDED_COLUMNS) | set(meta))
    non_feature = ADDED_COLUMNS + meta + leaks
    steps.append("라벨: CSV 폴더명을 5개 클래스로 묶었다 ("
                 + ", ".join(f"{k} {v:,}" for k, v in label_counts.items()) + ").")
    steps.append(f"컬럼 정리: 메타 컬럼 {len(meta)}개" + (f"와 누수 의심 컬럼 {len(leaks)}개" if leaks else "")
                 + "를 특성에서 뺐다.")

    # ④ 분할 (그룹 키 = 특성 후보: 메타·누수·추가 컬럼을 뺀 숫자 컬럼, 전처리와 무관하게 하나로 고정)
    key_cols = [c for c in df.columns if c not in non_feature and pd.api.types.is_numeric_dtype(df[c])]
    split, how, split_info = load_or_make_split(df, y, key_cols, paths["splits"])
    sizes = split.value_counts().reindex(SPLIT_NAMES).fillna(0).astype(int).to_dict()
    steps.append(f"분할: {how} — train {sizes['train']:,} / valid {sizes['valid']:,} / test {sizes['test']:,}건.")
    steps.append(f"분할 검증: 그룹 {split_info['groups']:,}개 중 같은 특성 행이 2개 이상인 그룹 "
                 f"{split_info['dup_groups']:,}개({split_info['dup_group_rows']:,}행), 라벨이 섞인 그룹 "
                 f"{split_info['mixed_groups']:,}개({split_info['mixed_group_rows']:,}행), split을 넘나드는 그룹 0개.")
    train_mask = split == "train"
    if sample_per_class:
        idx = (df.index[train_mask].to_series().groupby(y[train_mask])
               .apply(lambda s: s.sample(min(len(s), sample_per_class), random_state=SEED)))
        train_mask = df.index.isin(idx.values)
        steps.append(f"학습 데이터: train에서 클래스별 최대 {sample_per_class:,}건, 총 {train_mask.sum():,}건을 뽑았다.")

    # ⑤ 전처리 (train으로만 fit)
    raw_cols = [c for c in df.columns if c not in non_feature]
    prep = PREPROCESSORS[preprocess](df.loc[train_mask, raw_cols], **(preprocess_params or {}))
    prep.update({"preprocess_id": preprocess, "params": preprocess_params or {}, "classes": CLASSES,
                 "label_version": LABEL_VERSION,
                 "dropped_columns": sorted(set(df.columns) - set(prep["features"]))})
    steps.append(f"전처리: `{preprocess}` ({prep.get('description', '')}) — 특성 {len(prep['features'])}개, "
                 f"제외 컬럼 {len(prep['dropped_columns'])}개.")

    valid_mask, test_mask = split == "valid", split == "test"
    ds = Dataset(
        X_train=transform(df.loc[train_mask], prep), y_train=y[train_mask].to_numpy(),
        X_valid=transform(df.loc[valid_mask], prep), y_valid=y[valid_mask].to_numpy(),
        X_test=transform(df.loc[test_mask], prep), y_test=y[test_mask].to_numpy(),
        prep=prep, raw_sample=df.loc[valid_mask, raw_cols].head(2000).reset_index(drop=True),
        info={"drive_root": str(root), "merged_csv": str(merged), "n_raw": merge_info["total_rows"],
              "label_counts": label_counts, "split_version": SPLIT_VERSION, "split_sizes": sizes,
              "split_report": split_info, "split_key_columns": key_cols,
              "n_train": int(train_mask.sum()), "sample_per_class": sample_per_class,
              "meta_columns": meta, "leak_columns": leaks, "seed": SEED, "steps": steps})
    del df
    print(*steps, sep="\n")
    return ds
