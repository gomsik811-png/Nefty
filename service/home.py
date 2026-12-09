"""Open the project introduction page next to the existing dashboard.

Run ``streamlit run home.py`` to see both pages. ``streamlit run app.py``
still opens the dashboard alone; this file does not change it.
"""

import streamlit as st

PORTFOLIO_PAGE = "portfolio/page.py"
DASHBOARD_PAGE = "app.py"


def main() -> None:
    st.session_state["default_model_profile"] = "split_v3"
    navigation = st.navigation([
        st.Page(PORTFOLIO_PAGE, title="프로젝트 소개", icon=":material/slideshow:", default=True),
        st.Page(DASHBOARD_PAGE, title="관제 대시보드", icon=":material/monitoring:", url_path="dashboard"),
    ])
    navigation.run()


if __name__ == "__main__":
    main()
