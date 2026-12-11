"""Display the full dashboard and explain each region in context."""

from base64 import b64encode
from dataclasses import dataclass
from html import escape
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
SCREEN_WIDTH, SCREEN_HEIGHT = 1146, 930


@dataclass(frozen=True)
class Region:
    slug: str
    title: str
    box: tuple[int, int, int, int]
    function: str
    reason: str
    benefit: str


REGIONS = (
    Region(
        "window", "최근 구간 상태", (14, 128, 1118, 68),
        "10건이 모이기 전에는 집계 대기로 표시합니다.\n최근 10건 중 공격 의심이 5건 이상이면 공격 진행 중으로 표시합니다.",
        "현재 상태 옆에 의심 건수와 기준을 배치합니다.",
        "지금 조사할 구간이 있는지 먼저 판단할 수 있습니다.",
    ),
    Region(
        "totals", "누적 판정", (14, 203, 1118, 187),
        "이번 분석의 수신·공격 의심·주의·정상 건수를 집계합니다.\n아래에는 다섯 가지 예측 유형의 건수를 표시합니다.",
        "최근 구간과 전체 분석의 누계를 구분합니다.",
        "최근 구간이 정상으로 돌아와도 앞서 받은 의심 기록의 규모와 유형을 확인할 수 있습니다.",
    ),
    Region(
        "trend", "공격 흐름", (14, 399, 752, 307),
        "Flow 순서에 따른 의심 비율, 10건 단위 유형별 건수, 개별 공격 점수를 보여 줍니다.",
        "구간의 흐름, 유형 구성, 개별 점수에 맞춰 그래프를 나눴습니다.",
        "의심이 집중된 구간을 찾고 조사할 Flow를 좁힐 수 있습니다.",
    ),
    Region(
        "detail", "Flow 상세", (776, 399, 356, 213),
        "최신 Flow를 자동으로 표시합니다.\n번호를 직접 선택해 공격 점수와 상위 두 유형을 확인할 수 있습니다.",
        "그래프 옆에 상세를 배치해 같은 화면에서 이어서 확인할 수 있습니다.",
        "의심 구간에서 발견한 기록의 판정과 유형 후보를 함께 살펴볼 수 있습니다.",
    ),
    Region(
        "logs", "탐지 로그", (14, 746, 1118, 183),
        "Flow별 판정과 점수, 기준 변경에 따른 차이를 조회합니다.\n기록을 CSV로 내려받을 수 있습니다.",
        "전체 기록과 기준 변경 결과를 탭으로 구분합니다.",
        "조사한 기록을 Flow 번호로 다시 찾아 공유할 수 있습니다.",
    ),
)


def render_hotspot(region: Region, *, current: bool = False) -> str:
    left, top, width, height = region.box
    area = (
        f"left:{left / SCREEN_WIDTH:.5%};top:{top / SCREEN_HEIGHT:.5%};"
        f"width:{width / SCREEN_WIDTH:.5%};height:{height / SCREEN_HEIGHT:.5%}"
    )
    return (
        f'<a class="nefty-overview-area" href="#nefty-design-{region.slug}" style="{area}" '
        f'aria-label="{escape(region.title, quote=True)} 설명 보기"'
        f'{" aria-current=true" if current else ""}><span>{escape(region.title)}</span></a>'
    )


def render_card(region: Region, *, current: bool = False) -> str:
    items = (
        ("기능", region.function),
        ("설계 근거", region.reason),
        ("운영자 기대 효과", region.benefit),
    )
    notes = "".join(
        f"<div><dt>{label}</dt><dd>"
        + "".join(f"<p>{escape(sentence)}</p>" for sentence in body.splitlines())
        + "</dd></div>"
        for label, body in items
    )
    return (
        f'<article id="nefty-design-{region.slug}" class="nefty-overview-card{" is-active" if current else ""}" '
        f'tabindex="-1"><h2>{escape(region.title)}</h2><dl class="nefty-overview-notes">{notes}</dl></article>'
    )


def main() -> None:
    st.set_page_config(page_title="네프티파이 · 화면 설계", layout="wide")
    st.html(ROOT / "screen_spec.css")
    image = b64encode((ROOT / "screens" / "dashboard-overview.png").read_bytes()).decode("ascii")
    areas = "".join(render_hotspot(region, current=index == 0) for index, region in enumerate(REGIONS))
    cards = "".join(render_card(region, current=index == 0) for index, region in enumerate(REGIONS))
    script = (ROOT / "screen_spec.js").read_text(encoding="utf-8")
    with st.container(key="nefty_screen_spec"):
        st.html('<header class="nefty-spec-heading"><h1>화면 설계</h1></header>')
        st.html(
            '<section id="nefty-design-overview" class="nefty-overview">'
            '<div class="nefty-overview-map"><figure>'
            '<div class="nefty-overview-canvas">'
            f'<img class="nefty-overview-context" src="data:image/png;base64,{image}" '
            f'width="{SCREEN_WIDTH}" height="{SCREEN_HEIGHT}" '
            'alt="쇼핑몰 시나리오 60건 수신 완료 시점의 관제 대시보드 전체 화면">'
            '<div class="nefty-overview-sharp" aria-hidden="true"></div>'
            f'{areas}</div><figcaption>쇼핑몰 시나리오 60건 수신 완료 화면</figcaption>'
            '</figure></div>'
            f'<div class="nefty-overview-details">{cards}</div>'
            '<span class="nefty-overview-connector" aria-hidden="true" hidden></span>'
            f'</section><script>{script}</script>',
            unsafe_allow_javascript=True,
        )


if __name__ == "__main__":
    main()
