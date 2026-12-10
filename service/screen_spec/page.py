"""Interactive design reference for the Nefty monitoring dashboard."""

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
        "쇼핑몰 시나리오 순차 분석. 시작·일시 중지·재개·다시 재생과 수신 건수 표시.",
        "대기 화면에는 시작 버튼을 크게 두고, 탐지 중에는 제어 영역을 줄여 분석 결과에 공간을 내준다.",
        "첫 동작을 바로 찾고, 필요할 때 분석 위치를 유지한 채 멈출 수 있다.",
    ),
    Region(
        "탐지 설정", "ready.jpg", (37, 227, 286, 367),
        "사이드바의 모델, 공격 의심 기준 및 초기화",
        "탐지 모델과 공격 의심 기준을 확인하고, 슬라이더로 기준을 조정한다. 초기화는 현재 입력과 분석 내역을 비운다.",
        "지속적으로 참조하는 기준과 데이터를 초기화하는 조작을 결과 화면과 구분된 위치에 둔다.",
        "화면을 이동하지 않고도 어떤 모델과 기준으로 판정했는지 확인할 수 있다.",
    ),
    Region(
        "최근 구간 상태", "alert.jpg", (386, 254, 852, 140),
        "최근 10건 중 6건이 의심으로 분류된 구간",
        "10건 미만은 집계 대기. 최근 10건 중 공격 의심 5건 이상이면 공격 진행 중. 대표 유형·시작 Flow 표시.",
        "상태 이름 바로 옆에 집계 건수와 판단 기준을 배치해 색을 보지 않아도 의미와 근거를 읽을 수 있게 했다.",
        "현재 조사할 필요가 있는지 먼저 판단하고, 어디에서 어떤 유형을 살펴볼지 좁힐 수 있다.",
    ),
    Region(
        "누적 판정", "complete.jpg", (387, 406, 851, 309),
        "쇼핑몰 시나리오 60건 분석 후 누적 판정과 유형별 예측 건수",
        "현재 세션의 수신·공격 의심·주의·정상 건수를 합산한다. 아래 카드는 모델이 예측한 다섯 유형의 건수를 표시한다.",
        "최근 10건의 상황과 세션 전체 규모를 나누고, 위험 판정과 유형 분류를 별도 행으로 구성했다.",
        "현재 구간이 정상으로 돌아온 뒤에도 이번 분석에서 어떤 규모와 유형의 의심 기록이 있었는지 파악할 수 있다.",
    ),
    Region(
        "공격 흐름", "detail.jpg", (388, 251, 568, 463),
        "공격 의심 추이와 그래프 전환 메뉴",
        "Flow 번호 기준으로 최근 의심 비율, 10건 단위 유형별 건수, 개별 공격 점수를 각각 확인한다.",
        "구간 변화, 유형 구성, 개별 점수는 읽는 방법이 달라 각각의 그래프로 제공한다.",
        "의심이 늘어난 범위를 찾고, 필요한 관점으로 전환해 상세 조사 후보를 좁힐 수 있다.",
    ),
    Region(
        "Flow 상세", "detail.jpg", (970, 250, 267, 459),
        "33번 Flow의 공격 점수, 예측 유형, 다음 후보",
        "최근 Flow를 자동으로 표시하거나 번호를 직접 선택한다. 공격 점수와 유형별 상위 두 후보를 확인한다.",
        "그래프 옆에 개별 결과를 놓고 공격 의심 정도와 유형 후보 점수를 구분해 표시한다.",
        "눈에 띈 Flow의 판단 근거를 확인하고, 점수가 가까운 유형은 함께 검토할 수 있다.",
    ),
    Region(
        "탐지 로그와 검증", "validation.jpg", (385, 2, 854, 714),
        "탐지 로그, CSV 내려받기 및 정답 라벨 비교",
        "전체 기록과 기본 기준 대비 변경 건을 조회하고 CSV로 저장한다. 정답 라벨이 있는 표본에서는 유형별 결과와 불일치 기록을 확인한다.",
        "추적과 공유 기능을 하단에 모으고, 정답 비교는 필요한 경우에만 펼쳐 보도록 구성했다.",
        "조사가 필요한 기록을 번호로 찾아 공유하고, 표본에 정답이 있으면 모델이 혼동한 사례도 확인할 수 있다.",
    ),
)


def render_preview(region: Region, zoom: bool) -> None:
    image = b64encode((ROOT / "screens" / region.image).read_bytes()).decode("ascii")
    left, top, width, height = region.box
    frame_width, frame_height = SCREEN_WIDTH, SCREEN_HEIGHT
    frame_left, frame_top = 0, 0
    if zoom:
        frame_height = min(SCREEN_HEIGHT, height + 100)
        frame_width = min(SCREEN_WIDTH, max(width + 120, round(frame_height * 1.55)))
        frame_left = max(0, min(left - (frame_width - width) // 2, SCREEN_WIDTH - frame_width))
        frame_top = max(0, min(top - (frame_height - height) // 2, SCREEN_HEIGHT - frame_height))
    outline = (
        f"left:{(left - frame_left) / frame_width:.5%};top:{(top - frame_top) / frame_height:.5%};"
        f"width:{width / frame_width:.5%};height:{height / frame_height:.5%}"
    )
    image_position = (
        f"left:{-frame_left / frame_width:.5%};top:{-frame_top / frame_height:.5%};"
        f"width:{SCREEN_WIDTH / frame_width:.5%}"
    )
    st.html(
        f'<figure class="nefty-spec-capture">'
        f'<div class="nefty-spec-image" style="aspect-ratio:{frame_width}/{frame_height}">'
        f'<img src="data:image/jpeg;base64,{image}" alt="{escape(region.capture, quote=True)}" '
        f'width="{SCREEN_WIDTH}" height="{SCREEN_HEIGHT}" style="{image_position}">'
        f'<span class="nefty-spec-outline" style="{outline}" aria-hidden="true"></span>'
        f'</div><figcaption>{escape(region.capture)}</figcaption></figure>'
    )


def render_explanation(region: Region) -> None:
    with st.container(border=True, key="nefty_spec_explanation"):
        st.subheader(region.title)
        items = (
            ("기능", region.function),
            ("설계 근거", region.reason),
            ("운영자 기대 효과", region.benefit),
        )
        rows = "".join(
            f"<div><dt>{title}</dt><dd>{escape(body)}</dd></div>"
            for title, body in items
        )
        st.html(f'<dl class="nefty-spec-notes">{rows}</dl>')


def main() -> None:
    st.set_page_config(page_title="네프티파이 · 화면설계", layout="wide")
    st.html(ROOT / "screen_spec.css")
    with st.container(key="nefty_screen_spec"):
        st.html(
            '<header class="nefty-spec-heading"><h1>관제 대시보드 화면설계</h1>'
            '</header>'
        )
        area, view = st.columns((2, 1), vertical_alignment="bottom")
        selected = area.selectbox(
            "화면 영역",
            range(len(REGIONS)),
            format_func=lambda index: REGIONS[index].title,
            key="nefty_spec_region",
        )
        zoom = view.toggle("강조 영역 확대", key="nefty_spec_zoom")
        region = REGIONS[selected]
        with st.container(key="nefty_spec_panels"):
            preview, explanation = st.columns((1.75, 1), gap="small", vertical_alignment="top")
            with preview:
                render_preview(region, zoom)
            with explanation:
                render_explanation(region)
        st.caption("화면 예시 · 쇼핑몰 시나리오 60건, LightGBM 0753 모델")


if __name__ == "__main__":
    main()
