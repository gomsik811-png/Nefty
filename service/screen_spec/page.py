"""Annotated screen reference for the Nefty monitoring dashboard."""

from base64 import b64encode
from dataclasses import dataclass
from html import escape
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
SCREEN_WIDTH, SCREEN_HEIGHT = 1280, 720


@dataclass(frozen=True)
class Region:
    title: str
    image: str
    box: tuple[int, int, int, int]
    capture: str
    function: str
    reason: str
    benefit: str


REGIONS = (
    Region(
        "시나리오 제어", "ready.jpg", (389, 141, 859, 290),
        "대기 화면의 탐지 시작 영역",
        "쇼핑몰 시나리오를 순서대로 분석합니다.\n수신 건수를 보며 재생을 멈추거나 이어갈 수 있습니다.",
        "대기 화면에는 시작 버튼을 크게 배치합니다.\n탐지를 시작하면 제어 영역을 줄여 결과를 넓게 보여 줍니다.",
        "첫 동작을 바로 찾고, 필요할 때 같은 위치에서 분석 결과를 살펴볼 수 있습니다.",
    ),
    Region(
        "탐지 설정", "ready.jpg", (37, 227, 286, 367),
        "사이드바의 모델, 공격 의심 기준 및 초기화",
        "슬라이더로 공격 의심 기준을 조정합니다.\n초기화하면 현재 입력과 분석 내역이 지워집니다.",
        "탐지 모델과 판정 기준을 결과 옆의 고정된 위치에 배치합니다.",
        "결과를 보면서 어떤 모델과 기준이 적용됐는지 확인할 수 있습니다.",
    ),
    Region(
        "최근 구간 상태", "alert.jpg", (386, 254, 852, 140),
        "최근 10건 중 6건이 의심으로 분류된 구간",
        "10건이 모이기 전에는 집계 대기로 표시합니다.\n최근 10건 중 의심이 5건 이상이면 ‘공격 진행 중’으로 표시합니다.",
        "상태 이름 옆에 의심 건수와 기준을 배치합니다.\n공격 진행 중에는 대표 유형과 시작 번호도 표시합니다.",
        "지금 조사가 필요한지 판단하고, 확인할 구간과 유형을 좁힐 수 있습니다.",
    ),
    Region(
        "누적 판정", "complete.jpg", (387, 406, 851, 309),
        "쇼핑몰 시나리오 60건 분석 후 누적 판정과 유형별 예측 건수",
        "이번 분석의 수신·공격 의심·주의·정상 건수를 집계합니다.\n다섯 가지 예측 유형의 건수도 표시합니다.",
        "최근 구간과 누적 결과를 구분하고, 판정별 건수와 유형별 건수를 두 줄에 배치합니다.",
        "최근 구간이 정상으로 돌아와도, 앞서 받은 의심 기록의 규모와 유형을 확인할 수 있습니다.",
    ),
    Region(
        "공격 흐름", "detail.jpg", (388, 251, 568, 463),
        "공격 의심 추이와 그래프 전환 메뉴",
        "Flow 순서에 따른 의심 비율, 10건 단위 유형별 건수, 개별 공격 점수를 보여 줍니다.",
        "구간의 흐름, 유형 구성, 개별 점수를 서로 다른 그래프로 제공합니다.",
        "의심 비율이 높아진 구간을 찾고, 필요에 따라 유형이나 개별 점수를 살펴볼 수 있습니다.",
    ),
    Region(
        "Flow 상세", "detail.jpg", (970, 250, 267, 459),
        "33번 Flow의 공격 점수, 예측 유형, 다음 후보",
        "최근 Flow를 자동으로 표시합니다.\n번호를 직접 선택해 공격 점수와 상위 두 유형을 확인할 수 있습니다.",
        "그래프 옆에 상세 결과를 배치합니다.\n공격 점수와 유형별 점수를 구분해 표시합니다.",
        "의심 구간에서 발견한 기록을 바로 살펴보고, 점수가 비슷한 유형을 함께 검토할 수 있습니다.",
    ),
    Region(
        "탐지 로그와 검증", "validation.jpg", (385, 2, 854, 714),
        "탐지 로그, CSV 내려받기 및 정답 라벨 비교",
        "Flow 기록과 기준 변경 결과를 조회합니다.\n분석 기록은 CSV로 내려받을 수 있습니다.",
        "기록 조회와 내보내기를 하단에 모읍니다.\n정답이 있는 입력에서 비교 영역을 펼칠 수 있습니다.",
        "조사할 기록을 번호로 찾아 공유하고, 정답과 예측 유형이 달랐던 사례를 검토할 수 있습니다.",
    ),
)


def render_region(region: Region) -> None:
    image = b64encode((ROOT / "screens" / region.image).read_bytes()).decode("ascii")
    left, top, width, height = region.box
    frame_height = min(SCREEN_HEIGHT, height + 92)
    frame_width = min(SCREEN_WIDTH, max(width + 116, round(frame_height * 1.54)))
    frame_left = max(0, min(left - (frame_width - width) // 2, SCREEN_WIDTH - frame_width))
    frame_top = max(0, min(top - (frame_height - height) // 2, SCREEN_HEIGHT - frame_height))
    focus_left, focus_top = left - frame_left, top - frame_top
    focus = (
        f"--focus-left:{focus_left / frame_width:.5%};--focus-top:{focus_top / frame_height:.5%};"
        f"--focus-width:{width / frame_width:.5%};--focus-height:{height / frame_height:.5%};"
        f"--focus-right:{(focus_left + width) / frame_width:.5%};"
        f"--focus-bottom:{(focus_top + height) / frame_height:.5%};"
        f"--focus-center-x:{(focus_left + width / 2) / frame_width:.5%};"
        f"--focus-center-y:{(focus_top + height / 2) / frame_height:.5%}"
    )
    image_position = (
        f"left:{-frame_left / frame_width:.5%};top:{-frame_top / frame_height:.5%};"
        f"width:{SCREEN_WIDTH / frame_width:.5%};height:{SCREEN_HEIGHT / frame_height:.5%}"
    )
    clip = (
        f"inset({top / SCREEN_HEIGHT:.5%} {(SCREEN_WIDTH - left - width) / SCREEN_WIDTH:.5%} "
        f"{(SCREEN_HEIGHT - top - height) / SCREEN_HEIGHT:.5%} {left / SCREEN_WIDTH:.5%})"
    )
    labels_and_notes = (
        ("기능", region.function),
        ("설계 근거", region.reason),
        ("운영자 기대 효과", region.benefit),
    )
    notes = "".join(
        f"<div><dt>{label}</dt><dd>"
        + "".join(f"<p>{escape(sentence)}</p>" for sentence in body.splitlines())
        + "</dd></div>"
        for label, body in labels_and_notes
    )
    image_source = f"data:image/jpeg;base64,{image}"
    st.html(
        f'<section class="nefty-spec-section" aria-label="{escape(region.title, quote=True)}">'
        f'<h2>{escape(region.title)}</h2><p class="nefty-spec-caption">{escape(region.capture)}</p>'
        '<div class="nefty-spec-story">'
        f'<figure class="nefty-spec-figure" style="{focus}">'
        f'<div class="nefty-spec-image" style="aspect-ratio:{frame_width}/{frame_height}">'
        f'<img class="nefty-spec-context" src="{image_source}" alt="" style="{image_position}">'
        f'<img class="nefty-spec-detail" src="{image_source}" alt="{escape(region.capture, quote=True)}" '
        f'style="{image_position};clip-path:{clip}">'
        '<span class="nefty-spec-outline" aria-hidden="true"></span>'
        '</div><span class="nefty-spec-connector" aria-hidden="true"></span></figure>'
        f'<div class="nefty-spec-explanation"><dl class="nefty-spec-notes">{notes}</dl></div>'
        "</div></section>"
    )


def main() -> None:
    st.set_page_config(page_title="네프티파이 · 화면 설계", layout="wide")
    st.html(ROOT / "screen_spec.css")
    with st.container(key="nefty_screen_spec"):
        st.html('<header class="nefty-spec-heading"><h1>화면 설계</h1></header>')
        for region in REGIONS:
            render_region(region)


if __name__ == "__main__":
    main()
