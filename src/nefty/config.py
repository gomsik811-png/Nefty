"""팀 공통 상수. 값 변경 시 버전을 올리고 팀에 공지한다 (IO_SCHEMA §④)."""

from pathlib import Path

SEED = 42

# ---- label-v1 : 클래스 순서 고정 (모델 출력 확률의 열 순서) ----
LABEL_VERSION = "label-v1"
CLASSES = ["Normal", "DDoS", "DoS", "Reconnaissance", "Mirai"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# 원본 공격 그룹/정상 유형 문자열 → label-v1.
# TBD(D3): 실제 CSV의 그룹 문자열을 확인해 키를 맞춘다. 비교는 소문자로 한다.
GROUP_TO_LABEL = {
    "sensor": "Normal",
    "ssh": "Normal",
    "grafana": "Normal",
    "normal": "Normal",
    "ddos": "DDoS",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "recon": "Reconnaissance",
    "mirai": "Mirai",
}
# 위 매핑에 없는 그룹(Web-based, Brute Force, Spoofing, FDI, Backdoor/C2 등)은 제외한다.

# ---- raw-v1 : 원본 컬럼 역할 ----
RAW_SCHEMA_VERSION = "raw-v1"
# TBD(D3): 실제 컬럼명으로 교체. 라벨/그룹 컬럼은 반드시 지정해야 로드가 동작한다.
LABEL_COLUMN = None          # 세부 공격 유형 컬럼명
GROUP_COLUMN = "attack_group"  # 로드 시 CSV 상위 폴더명(Original/<그룹>/)으로 만든 컬럼
# 특성으로 쓰면 누수가 되는 메타 컬럼 (IP, 포트, 시각, Flow ID 등)
META_COLUMNS: list[str] = []
# 세션/시간 기준 분할에 쓸 컬럼 (없으면 None → 층화 무작위 분할)
SPLIT_GROUP_COLUMN = None

# ---- Drive 하위 경로 (DRIVE_ROOT 아래) ----
RAW_DIR = "02. 원본 데이터 파일"
PREP_DIR = "03. 데이터 전처리 소스 및 결과 파일"
MODEL_DIR = "05. 모델링 저장"
SPLIT_VERSION = "split_v1"


TEAM_FOLDER_NAME = "04. 2조 작업 파일"
TEAM_FOLDER_ID = "1WDBKCtnkzO5UDSBy7nmVO9BvgrQlg401"


def find_drive_root(drive_mount: str | Path = "/content/drive", name: str = TEAM_FOLDER_NAME,
                    max_depth: int = 4) -> Path:
    """마운트된 Drive에서 팀 폴더를 찾는다.

    팀 폴더는 내 드라이브 최상위가 아닐 수도 있고(하위 폴더에 있음), 공유받은 경우 바로가기로만 보인다.
    1) 바로가기 대상 경로(.shortcut-targets-by-id/<폴더ID>) 2) MyDrive 아래 max_depth 단계까지 이름 검색.
    """
    import os
    import unicodedata

    base = Path(drive_mount)
    target = unicodedata.normalize("NFC", name)
    by_id = base / ".shortcut-targets-by-id" / TEAM_FOLDER_ID
    if by_id.is_dir():
        for child in by_id.iterdir():
            if unicodedata.normalize("NFC", child.name) == target:
                return child
        return by_id
    my = base / "MyDrive"
    root_depth = len(my.parts)
    for dirpath, dirnames, _ in os.walk(my):
        for d in dirnames:
            if unicodedata.normalize("NFC", d) == target:
                return Path(dirpath) / d
        if len(Path(dirpath).parts) - root_depth >= max_depth:
            dirnames[:] = []
    raise FileNotFoundError(
        f"Drive에서 '{name}' 폴더를 찾지 못했습니다. 공유받은 폴더라면 Drive 웹에서 "
        f"'바로가기 추가 → 내 드라이브'를 하거나, 노트북 0단계의 DRIVE_ROOT에 실제 경로를 넣으세요.")


def drive_paths(drive_root: str | Path) -> dict[str, Path]:
    """DRIVE_ROOT 기준 팀 폴더 경로를 돌려준다."""
    root = Path(drive_root)
    return {
        "raw": root / RAW_DIR,
        "prep": root / PREP_DIR,
        "merged": root / PREP_DIR / "merged",
        "splits": root / PREP_DIR / "splits",
        "runs": root / MODEL_DIR / "runs",
    }
