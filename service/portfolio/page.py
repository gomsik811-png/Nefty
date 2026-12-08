"""Project introduction page that presents the service like a slide deck.

home.py registers this file next to the existing dashboard (app.py). The page
reads only portfolio/ files, so it opens without the model or the demo CSV.
"""

import streamlit as st

from portfolio import slides
from portfolio.content import (
    ARCHITECTURE_PATH, STYLE_PATH, load_content, load_demo_summary, load_feature_correlation,
)

DASHBOARD_PAGE = "app.py"
PLAYER_HEIGHT = 252


def open_dashboard_button(key: str) -> None:
    if st.button("관제 대시보드에서 직접 재생", key=key, type="primary", icon=":material/play_arrow:"):
        st.switch_page(DASHBOARD_PAGE)


def render_cover(content: dict) -> None:
    with st.container(key="pf_cover"):
        st.html(slides.cover_html(content))
        with st.container(horizontal=True, key="pf_cover_actions"):
            open_dashboard_button("pf_play_cover")
            st.link_button("GitHub 저장소", content["cover"]["repo_url"], icon=":material/code:")
        st.html(slides.cover_footer_html(content))


def render_architecture(number: int, total: int, slide: dict) -> None:
    st.html(slides.slide_head_html(number, total, slide))
    if ARCHITECTURE_PATH.is_file():
        st.image(str(ARCHITECTURE_PATH), caption=slide["image_caption"])
    else:
        st.html(slides.missing_html("시스템 구성도 이미지(portfolio/architecture.png)가 없어 표시하지 않습니다."))
    st.html(slides.slide_tail_html(slide))


def render_demo(number: int, total: int, slide: dict, summary: dict | None) -> None:
    st.html(slides.demo_head_html(number, total, slide, summary))
    if summary is not None:
        st.iframe(slides.demo_player_html(summary), height=PLAYER_HEIGHT)
    with st.container(horizontal=True, key="pf_demo_actions", vertical_alignment="center"):
        open_dashboard_button("pf_play_demo")
        st.html(slides.cta_note_html(slide))
    st.html(slides.demo_tail_html(slide, summary))


def main() -> None:
    st.set_page_config(page_title="네프티파이 · 프로젝트 소개", layout="wide")
    st.html(STYLE_PATH)
    content = load_content()
    summary = load_demo_summary()
    correlation = load_feature_correlation()
    total = len(content["slides"])

    st.html(slides.dot_nav_html(content))
    render_cover(content)
    for number, slide in enumerate(content["slides"], start=1):
        with st.container(key=f"pf_slide_{slide['id']}"):
            if slide["kind"] == "image":
                render_architecture(number, total, slide)
            elif slide["kind"] == "demo":
                render_demo(number, total, slide, summary)
            else:
                st.html(slides.slide_html(number, total, slide, content, correlation))


if __name__ == "__main__":
    main()
