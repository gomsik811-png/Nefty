"""U5 read_flows·session_csv_source: 잘못된 CSV를 이유와 함께 거절하는가."""

from io import BytesIO

import pytest

from conftest import DEMO_CSV
from csv_picker import MAX_CSV_BYTES, session_csv_source
from inference import read_flows


def csv_bytes(frame) -> BytesIO:
    return BytesIO(frame.to_csv(index=False).encode("utf-8"))


def test_u5a_valid_csv_is_read_in_replay_order(features):
    data = read_flows(DEMO_CSV, features)
    assert len(data) == 100
    assert data["replay_order"].tolist() == list(range(1, 101))
    assert data["실제 유형"].notna().all()


def duplicate_rate(frame) -> BytesIO:
    text = frame.to_csv(index=False).splitlines()
    rate = frame.columns.get_loc("Rate")
    lines = [text[0] + ",Rate"] + [line + "," + line.split(",")[rate] for line in text[1:]]
    return BytesIO("\n".join(lines).encode("utf-8"))


BAD_CSVS = {
    "1_empty": (lambda f: BytesIO(b""), "첫 줄에 컬럼 이름이 필요해요"),
    "2_header_only": (lambda f: csv_bytes(f.head(0)), "분석할 Flow가 없어요"),
    "3_missing_rate": (lambda f: csv_bytes(f.drop(columns=["Rate"])), "필수 특성 1개 누락"),
    "4_duplicate_column": (duplicate_rate, "중복 컬럼 이름"),
    "5_text_in_rate": (lambda f: csv_bytes(f.assign(Rate=f["Rate"].astype(object).where(f.index != 1, "abc"))),
                       "숫자로 읽을 수 없는 특성 값"),
    "6a_replay_order_zero": (lambda f: csv_bytes(f.assign(replay_order=[0, 1, 2])), "1 이상의 정수"),
    "6b_replay_order_duplicate": (lambda f: csv_bytes(f.assign(replay_order=[1, 1, 2])), "재생 순번이 중복"),
}


@pytest.mark.parametrize("case", BAD_CSVS)
def test_u5b_bad_csv_is_rejected_with_reason(case, features, demo_frame):
    make, message = BAD_CSVS[case]
    with pytest.raises(ValueError, match=message):
        read_flows(make(demo_frame.head(3).copy()), features)


def test_u5c_over_5mb_is_rejected():
    text = "a" * (MAX_CSV_BYTES + 1)
    with pytest.raises(ValueError, match="최대 5MB"):
        session_csv_source({"name": "big.csv", "text": text})


def test_u5c_non_csv_name_is_rejected():
    with pytest.raises(ValueError, match="CSV 파일을 선택해 주세요"):
        session_csv_source({"name": "flows.txt", "text": "a,b\n1,2\n"})


def test_u5c_valid_csv_is_returned_as_is():
    text = DEMO_CSV.read_text(encoding="utf-8")
    source, name = session_csv_source({"name": DEMO_CSV.name, "text": text})
    assert name == DEMO_CSV.name
    assert source.read() == text.encode("utf-8")
