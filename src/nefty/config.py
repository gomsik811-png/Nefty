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
GROUP_COLUMN = None          # 공격 그룹(상위) 컬럼명
# 특성으로 쓰면 누수가 되는 메타 컬럼 (IP, 포트, 시각, Flow ID 등)
META_COLUMNS: list[str] = []
# 세션/시간 기준 분할에 쓸 컬럼 (없으면 None → 층화 무작위 분할)
SPLIT_GROUP_COLUMN = None

# ---- Drive 하위 경로 (DRIVE_ROOT 아래) ----
RAW_DIR = "02. 원본 데이터 파일"
PREP_DIR = "03. 데이터 전처리 소스 및 결과 파일"
MODEL_DIR = "05. 모델링 저장"
SPLIT_VERSION = "split_v1"


def drive_paths(drive_root: str | Path) -> dict[str, Path]:
    """DRIVE_ROOT 기준 팀 폴더 경로를 돌려준다."""
    root = Path(drive_root)
    return {
        "raw": root / RAW_DIR,
        "prep": root / PREP_DIR,
        "splits": root / PREP_DIR / "splits",
        "runs": root / MODEL_DIR / "runs",
    }
