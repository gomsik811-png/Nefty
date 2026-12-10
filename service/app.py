"""Nefty monitoring dashboard: receive Flows, classify them with LightGBM and track attack windows."""

from os import getenv
from pathlib import Path
from time import monotonic

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lightgbm.basic import LightGBMError

from csv_picker import MAX_CSV_MB, select_session_csv, session_csv_source
from inference import (
    CLASS_NAMES, ENDPOINT_LABELS, INFERENCE_TIME_COLUMN, INFERENCE_TIME_KIND_COLUMN,
    SCORE_COLUMNS, SINGLE_FLOW_TIMING, FlowModel, get_model_profile, read_flows,
)
from monitoring import ACTIVE_ATTACK_RATIO, TREND_WINDOW, recent_alerts, window_status


ROOT = Path(__file__).resolve().parent
LIVE_SOURCE = ROOT / "nefty_shopping_mall_scenario.csv"
LIVE_SOURCE_NAME = "쇼핑몰 시나리오"
# CSV upload stays available for development: NEFTY_ALLOW_UPLOAD=1
ALLOW_UPLOAD = getenv("NEFTY_ALLOW_UPLOAD") == "1"
BASELINE_THRESHOLD = 70
WARNING_THRESHOLD = 40
REPLAY_INTERVAL = 1.0
FLOWS_PER_GROUP = 10
TIMELINE_LIMIT = 120
TYPE_COLORS = ["#8498ae", "#5a9ef0", "#28c4a3", "#f0ad5a", "#b28bf1"]
SCORE_FORMAT = ".6%"
HISTORY_ROW_HEIGHT = 37


def dashboard_model_profile():
    return get_model_profile(default=st.session_state.get("default_model_profile", "split_v2"))


@st.cache_resource
def load_model(profile):
    return FlowModel.load(
        profile.model_directory, expected_run_id=profile.run_id, expected_split=profile.split_version,
    )


def risk_status(scores, threshold):
    return np.select(
        [scores.ge(threshold / 100), scores.ge(WARNING_THRESHOLD / 100)],
        ["공격 의심", "주의"],
        default="정상",
    )


def advance_replay(count=1):
    flows = st.session_state["flows"]
    start = st.session_state["cursor"]
    stop = min(start + count, len(flows))
    if start == stop:
        return
    try:
        model = load_model(dashboard_model_profile())
        inference_ms = []
        history = model.predict(flows.iloc[start:stop], inference_ms=inference_ms)
    except (LightGBMError, ValueError) as error:
        st.session_state["replay_error"] = f"Flow 분석 실패 — {error}"
        st.session_state["running"] = False
        return
    st.session_state["history"].append(history)
    st.session_state["cursor"] = stop
    st.session_state["last_processing"] = (len(history), inference_ms[0])
    st.session_state.pop("replay_error", None)
    if stop == len(flows):
        st.session_state["running"] = False


def summarize(history):
    labels = history["실제 유형"]
    predicted = history["예측 유형"]
    output = pd.DataFrame({
        "유형": CLASS_NAMES,
        "예측 건수": predicted.value_counts().reindex(CLASS_NAMES, fill_value=0).to_numpy(),
    })
    labeled = labels.notna()
    if labeled.any():
        labels = labels.loc[labeled]
        actual_counts = labels.value_counts().reindex(CLASS_NAMES, fill_value=0)
        matches = labels[labels.eq(predicted.loc[labeled])].value_counts().reindex(CLASS_NAMES, fill_value=0)
        output["실제 건수"] = actual_counts.to_numpy()
        output["정확히 분류한 건수"] = matches.to_numpy()
        output["재현율"] = (matches / actual_counts.replace(0, np.nan)).to_numpy()
    return output


def grouped_type_counts(result):
    rows = result[["replay_order", "예측 유형"]].assign(
        **{"구간 번호": np.arange(len(result)) // FLOWS_PER_GROUP}
    )
    groups = rows.groupby("구간 번호", sort=False)["replay_order"].agg(
        first="first", last="last", total="size"
    )
    groups["순번 구간"] = [
        f"{first:,.0f}–{last:,.0f}" if first != last else f"{first:,.0f}"
        for first, last in zip(groups["first"], groups["last"])
    ]
    groups["집계 건수"] = groups["total"].map(lambda total: f"{total}/{FLOWS_PER_GROUP}건")
    counts = rows.groupby(["구간 번호", "예측 유형"], sort=False).size().rename("Flow 건수").reset_index()
    counts["유형 순서"] = counts["예측 유형"].map({name: index for index, name in enumerate(CLASS_NAMES)})
    return counts.join(groups[["순번 구간", "집계 건수"]], on="구간 번호")


def show_chart(chart):
    styled = (
        chart.properties(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#b6c5d6", titleColor="#dce6f2", labelFontSize=15,
            titleFontSize=15, titlePadding=12, labelPadding=7,
            gridColor="#293b4f", domain=False, tickSize=0,
        )
        .configure_legend(labelColor="#dce6f2", labelFontSize=15, symbolSize=100, padding=8)
    )
    st.altair_chart(styled, width="stretch", theme=None)


def render_trend_chart(result, threshold, axis_title):
    columns = ["replay_order", "현재 판정", "예측 유형", "공격 점수"]
    context = result.loc[:, columns].tail(TIMELINE_LIMIT + TREND_WINDOW - 1)
    data = recent_alerts(context).tail(TIMELINE_LIMIT)
    latest = data.iloc[-1]
    caption = f"최근 최대 {TREND_WINDOW}건 기준 · Flow 의심 기준 {threshold}%"
    if len(result) > TIMELINE_LIMIT:
        caption += f" · 최근 {TIMELINE_LIMIT}건 표시"
    st.caption(caption)

    x_scale = alt.Scale(zero=False, nice=False)
    x = alt.X(
        "replay_order:Q", scale=x_scale, title=axis_title,
        axis=alt.Axis(tickMinStep=1, labelOverlap="greedy"),
    )
    tooltip = [
        alt.Tooltip("replay_order:Q", title=axis_title, format="d"),
        alt.Tooltip("공격 의심 비율:Q", format=".0%"),
        alt.Tooltip("공격 의심 건수:Q", format="d"),
        alt.Tooltip("집계 대상:Q", format="d"),
    ]
    hover = alt.selection_point(fields=["replay_order"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    trend = alt.Chart(data).encode(
        x=alt.X("replay_order:Q", scale=x_scale, axis=None),
        y=alt.Y(
            "공격 의심 비율:Q", title="공격 의심 비율", scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1]),
        ),
    )
    shade = alt.Gradient(
        gradient="linear", x1=0, x2=0, y1=1, y2=0,
        stops=[alt.GradientStop(color="#131e2c", offset=0), alt.GradientStop(color="#22d3ee", offset=1)],
    )
    area = trend.mark_area(color=shade, opacity=0.32)
    line = trend.mark_line(color="#4de3f5", strokeWidth=2.5)
    focus = trend.mark_point(filled=True, color="#4de3f5", size=58).transform_filter(
        hover | (alt.datum.replay_order == int(latest["replay_order"]))
    )
    selectors = trend.mark_point(opacity=0).encode(tooltip=tooltip).add_params(hover)
    curve = (area + line + focus + selectors).properties(height=217)

    timeline = alt.Chart(data).mark_circle(size=50, opacity=0.9).encode(
        x=x,
        y=alt.Y("예측 유형:N", sort=list(CLASS_NAMES), title=None, axis=alt.Axis(labelLimit=94, grid=True)),
        color=alt.Color(
            "예측 유형:N", scale=alt.Scale(domain=list(CLASS_NAMES), range=TYPE_COLORS), legend=None,
        ),
        tooltip=[
            alt.Tooltip("replay_order:Q", title=axis_title, format="d"),
            "예측 유형:N", "현재 판정:N", alt.Tooltip("공격 점수:Q", format=SCORE_FORMAT),
        ],
    ).properties(
        height=122,
        title=alt.TitleParams("Flow별 예측 유형", anchor="start", color="#dce6f2", fontSize=15, offset=9),
    )
    with st.container(key="nefty_trend_chart"):
        show_chart(alt.vconcat(curve, timeline, spacing=14).resolve_scale(x="shared"))


def render_type_chart(result):
    first = max(0, len(result) - TIMELINE_LIMIT)
    first -= first % FLOWS_PER_GROUP
    recent = result.iloc[first:]
    chart = alt.Chart(grouped_type_counts(recent)).mark_bar().encode(
        x=alt.X(
            "순번 구간:O", title="Flow 번호 구간",
            sort=alt.EncodingSortField(field="구간 번호", op="min", order="ascending"),
            axis=alt.Axis(labelAngle=0, labelOverlap="greedy"),
            scale=alt.Scale(paddingInner=0.24, paddingOuter=0.09),
        ),
        y=alt.Y(
            "Flow 건수:Q", title="Flow 건수", stack="zero",
            scale=alt.Scale(domain=[0, FLOWS_PER_GROUP]), axis=alt.Axis(values=[0, 2, 4, 6, 8, 10]),
        ),
        color=alt.Color(
            "예측 유형:N", title=None,
            scale=alt.Scale(domain=list(CLASS_NAMES), range=TYPE_COLORS),
            legend=alt.Legend(orient="bottom", columns=3),
        ),
        order=alt.Order("유형 순서:Q", sort="ascending"),
        tooltip=["순번 구간:O", "예측 유형:N", alt.Tooltip("Flow 건수:Q", format="d"), "집계 건수:N"],
    )
    caption = f"수신 순서 기준 {FLOWS_PER_GROUP}건 단위"
    if first:
        caption += f" · 최근 {len(recent):,}건 표시"
    st.caption(caption)
    show_chart(chart.properties(height=300))


def render_attack_chart(result, threshold, axis_title):
    chart_data = result[["replay_order", "예측 유형", "공격 점수"]].tail(TIMELINE_LIMIT)
    x_axis = alt.X("replay_order:Q", title=axis_title, axis=alt.Axis(tickMinStep=1))
    dots = alt.Chart(chart_data).mark_circle(size=67, opacity=0.82, color="#5a9ef0").encode(
        x=x_axis,
        y=alt.Y("공격 점수:Q", title="공격 점수 (%)", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("replay_order:Q", title=axis_title, format="d"), "예측 유형:N",
                 alt.Tooltip("공격 점수:Q", format=SCORE_FORMAT)],
    )
    line = alt.Chart(pd.DataFrame({"공격 의심 기준": [threshold / 100]})).mark_rule(
        color="#f0ad5a", strokeDash=[5, 4]
    ).encode(y="공격 의심 기준:Q", tooltip=[alt.Tooltip("공격 의심 기준:Q", format=".0%")])
    caption = f"점선 · 공격 의심 기준 {threshold}%"
    if len(result) > TIMELINE_LIMIT:
        caption += f" · 최근 {TIMELINE_LIMIT}건 표시"
    st.caption(caption)
    show_chart((dots + line).properties(height=300))


def render_flow_detail(result):
    st.subheader("Flow 상세")
    indexed = result.set_index("replay_order")
    selected = st.selectbox(
        "Flow 선택", [None, *indexed.index], key="detail_flow",
        format_func=lambda order: "최근 Flow 자동 선택" if order is None
        else f"#{order:,.0f} · {indexed.at[order, '예측 유형']}",
    )
    if selected is None:
        selected = indexed.index[-1]
        st.caption(f"최근 Flow #{selected:,}")
    flow = indexed.loc[selected]
    top_two = flow[SCORE_COLUMNS].sort_values(ascending=False, kind="stable").head(2)
    status_color = {"공격 의심": "red", "주의": "orange", "정상": "gray"}
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.badge(flow["현재 판정"], color=status_color[flow["현재 판정"]])
        st.markdown(f"공격 점수 **{flow['공격 점수']:{SCORE_FORMAT}}**")
    for caption, (name, score) in zip(("예측 유형", "다음 후보"), top_two.items()):
        st.markdown(f"{caption} · **{name.removesuffix(' 점수')} {score:{SCORE_FORMAT}}**")
        st.progress(float(score))
    endpoints = [(label, flow[name]) for name, label in ENDPOINT_LABELS.items()
                 if name in flow and pd.notna(flow[name])]
    if endpoints:
        st.divider()
        for label, value in endpoints:
            st.text(f"{label} · {value}")


def render_window_status(result):
    status = window_status(result, replay_interval_seconds=REPLAY_INTERVAL)
    ready = status.count == TREND_WINDOW
    active = status.state == "공격 진행 중"
    minimum = int(np.ceil(TREND_WINDOW * ACTIVE_ATTACK_RATIO))
    with st.container(border=True, key="nefty_window"):
        headline, detail = st.columns([1, 2.6], gap="small", vertical_alignment="top")
        headline.markdown("**최근 구간 상태**")
        if ready:
            headline.badge(status.state, color="red" if active else "green")
            detail.markdown(f"최근 {TREND_WINDOW}건 중 **공격 의심 {status.suspect_count:,}건** ({status.suspect_ratio:.0%})")
            details = f"평균 공격 점수 {status.mean_attack_score:.1%}" if status.mean_attack_score is not None else "평균 공격 점수 —"
            if active:
                if status.representative_type:
                    details = f"대표 유형 {status.representative_type} · {details}"
                details += f" · 시작 Flow #{status.streak_start_replay_order:,}"
            detail.caption(details)
        else:
            headline.badge("집계 대기", color="gray")
            detail.markdown(f"**구간 집계 {status.count}/{TREND_WINDOW}건**")
        detail.caption(f"구간 기준 · 최근 {TREND_WINDOW}건 중 공격 의심 {minimum}건 이상")


def render_performance(result):
    times = result[INFERENCE_TIME_COLUMN]
    singles = times[result[INFERENCE_TIME_KIND_COLUMN].eq(SINGLE_FLOW_TIMING)]
    total_ms = times.sum()
    with st.expander("처리 성능", expanded=False):
        average, p95, throughput = st.columns(3, gap="small")
        average.metric("평균 추론 시간", f"{times.mean():,.2f} ms/건",
                       help="입력 변환부터 결과 정리까지의 건당 평균")
        p95.metric("단건 추론 P95", f"{singles.quantile(0.95):,.2f} ms" if len(singles) else "—",
                   help="단건 실측 중 95%가 이 값 이하")
        throughput.metric("추론 처리량", f"{len(times) * 1000 / total_ms:,.0f}건/초" if total_ms > 0 else "—")


def history_csv(result):
    exported = result.copy()
    for name in ("timestamp", *ENDPOINT_LABELS):
        if name in exported:
            value = exported[name].astype("string")
            formula = value.str.match(r"^\s*[=+@-]", na=False)
            exported.loc[formula, name] = "'" + value[formula]
    return exported.to_csv(index=False).encode("utf-8-sig")


def render_history(history, threshold):
    result = history.copy()
    score = result["공격 점수"]
    result["70% 기준 판정"] = risk_status(score, BASELINE_THRESHOLD)
    result["현재 판정"] = risk_status(score, threshold)
    result["현재 기준 (%)"] = threshold
    changed = result["70% 기준 판정"].ne(result["현재 판정"])

    render_window_status(result)
    with st.container(key="nefty_summary"):
        st.caption("누적 판정")
        total, alerts, warning, normal = st.columns(4, gap="small")
        total.metric("수신 Flow", f"{len(result):,}건", border=True)
        alerts.metric("공격 의심", f"{result['현재 판정'].eq('공격 의심').sum():,}건", border=True)
        warning.metric("주의", f"{result['현재 판정'].eq('주의').sum():,}건", border=True)
        normal.metric("정상", f"{result['현재 판정'].eq('정상').sum():,}건", border=True)

    summary = summarize(result)
    with st.container(key="nefty_type_totals"):
        st.caption("유형별 예측 건수")
        columns = st.columns(len(CLASS_NAMES), gap="small")
        for column, name, count in zip(columns, summary["유형"], summary["예측 건수"]):
            column.metric(name, f"{count:,}건", border=True)

    with st.container(key="nefty_analysis"):
        chart_column, detail_column = st.columns([2.1, 1], gap="small")
        order_title = "Flow 번호"
        with chart_column, st.container(border=True, key="nefty_plot"):
            st.subheader("공격 흐름")
            mode = st.segmented_control(
                "그래프 보기", ("공격 의심 추이", "유형별 건수", "개별 공격 점수"),
                default="공격 의심 추이", label_visibility="collapsed", key="graph_mode",
            )
            if mode == "개별 공격 점수":
                render_attack_chart(result, threshold, order_title)
            elif mode == "유형별 건수":
                render_type_chart(result)
            else:
                render_trend_chart(result, threshold, order_title)
        with detail_column, st.container(border=True, key="nefty_detail"):
            render_flow_detail(result)

    render_performance(result)
    endpoints = [name for name in ENDPOINT_LABELS if name in result]
    visible = [
        "replay_order", "timestamp", "Duration", "Number", "예측 유형",
        "공격 점수", "70% 기준 판정", "현재 판정", INFERENCE_TIME_COLUMN,
        *endpoints, *SCORE_COLUMNS,
    ]
    result["timestamp"] = result["timestamp"].astype("string").fillna("기록 없음")
    columns = {
        "replay_order": st.column_config.NumberColumn("Flow 번호"),
        "timestamp": st.column_config.TextColumn("수집 시각"),
        "Duration": st.column_config.NumberColumn("Flow 지속 (초)", format="%.3f"),
        "Number": st.column_config.NumberColumn("패킷 수"),
        INFERENCE_TIME_COLUMN: st.column_config.NumberColumn("추론 (ms/건)", format="%.3f"),
        **{name: st.column_config.TextColumn(ENDPOINT_LABELS[name]) for name in endpoints},
    }
    score_columns = ["공격 점수", *SCORE_COLUMNS]
    table = result.loc[:, visible].copy()
    table[score_columns] *= 100
    for key in score_columns:
        columns[key] = st.column_config.NumberColumn(f"{key} (%)", format="%.6f%%")

    st.subheader("탐지 로그")
    full_tab, changed_tab = st.tabs(["전체 Flow", "기준 변경 영향"])
    with full_tab:
        st.dataframe(table, hide_index=True, row_height=HISTORY_ROW_HEIGHT, column_config=columns)
    with changed_tab:
        st.caption(f"기본 {BASELINE_THRESHOLD}% 대비 · 판정 변경 {changed.sum():,}건")
        if changed.any():
            st.dataframe(table.loc[changed], hide_index=True, row_height=HISTORY_ROW_HEIGHT, column_config=columns)

    st.download_button(
        "탐지 로그 내려받기 (CSV)",
        data=history_csv(result),
        file_name="nefty_lightgbm_history.csv",
        mime="text/csv",
        on_click="ignore",
    )
    render_validation(result, summary)


def render_validation(result, summary):
    """Compare predictions with ground-truth labels, kept out of the main view."""
    labeled = result["실제 유형"].notna()
    if not labeled.any():
        return
    with st.expander("검증 · 정답 라벨과 비교", expanded=False):
        st.caption(f"정답 라벨 포함 {int(labeled.sum()):,}/{len(result):,}건")
        st.dataframe(
            summary, hide_index=True, row_height=HISTORY_ROW_HEIGHT,
            column_config={"재현율": st.column_config.NumberColumn(format="percent")},
        )
        missed = result.loc[labeled & result["실제 유형"].ne(result["예측 유형"]),
                            ["replay_order", "예측 유형", "실제 유형", "공격 점수"]]
        st.caption(f"유형 불일치 {len(missed):,}건")
        if len(missed):
            st.dataframe(
                missed, hide_index=True, row_height=HISTORY_ROW_HEIGHT,
                column_config={"replay_order": st.column_config.NumberColumn("Flow 번호"),
                               "공격 점수": st.column_config.NumberColumn(format="percent")},
            )


def load_live_source():
    """Read the live Flow source the first time detection starts."""
    model = load_model(dashboard_model_profile())
    try:
        flows = read_flows(LIVE_SOURCE, model.features)
    except (OSError, ValueError) as error:
        st.session_state["replay_error"] = f"시나리오 로드 실패 — {error}"
        return False
    st.session_state["flows"] = flows
    return True


def detection_status(cursor, size, running):
    if running:
        return "탐지 중"
    if size and cursor == size:
        return "수신 완료"
    return "일시 중지" if cursor else "대기 중"


def render_replay(threshold):
    flows = st.session_state.get("flows")
    size = 0 if flows is None else len(flows)
    if st.session_state["running"] and monotonic() >= st.session_state["next_tick"]:
        st.session_state["next_tick"] += REPLAY_INTERVAL
        advance_replay()
        if not st.session_state["running"]:
            st.rerun()

    cursor = st.session_state["cursor"]
    running = st.session_state["running"]
    finished = bool(size) and cursor == size
    ready = cursor == 0 and not running
    source = st.session_state.get("source_name", LIVE_SOURCE_NAME)
    panel = "nefty_replay_ready" if ready else "nefty_replay"
    with st.container(border=True, key=panel, gap="medium" if ready else "small"):
        if ready:
            heading, actions = st.container(gap="small"), st.container()
        else:
            heading, actions = st.columns([1, 1.65], gap="small", vertical_alignment="center")
        status = detection_status(cursor, size, running)
        with heading:
            if ready:
                uploaded = "source_name" in st.session_state
                st.subheader("CSV 분석" if uploaded else LIVE_SOURCE_NAME)
                st.text(source if uploaded else "준비된 Flow 순차 분석")
            else:
                st.subheader(f"{status} · {cursor:,}/{size:,}건")
                if cursor:
                    last = st.session_state["history"][-1].iloc[-1]
                    st.text(f"{source} · 최근 #{last['replay_order']:,.0f} {last['예측 유형']}")
        with actions, st.container(horizontal=True, gap="small"):
            action = "일시 중지" if running else "다시 재생" if finished else "탐지 재개" if cursor else "탐지 시작"
            if st.button(action, key="detection_control", type="primary",
                         help="현재 기록 초기화 후 같은 입력 재생" if finished else None,
                         icon=":material/pause:" if running else ":material/play_arrow:"):
                if running:
                    st.session_state["running"] = False
                elif flows is not None or load_live_source():
                    if finished:
                        reset_replay()
                    st.session_state["running"] = True
                    st.session_state["next_tick"] = monotonic()
                st.rerun()
        if "replay_error" in st.session_state:
            st.error(st.session_state["replay_error"])

    if cursor:
        history = pd.concat(st.session_state["history"], ignore_index=True)
        render_history(history, threshold)


def reset_replay():
    st.session_state["cursor"] = 0
    st.session_state["running"] = False
    st.session_state["history"] = []
    st.session_state.pop("last_processing", None)
    st.session_state.pop("detail_flow", None)
    st.session_state.pop("replay_error", None)


def render_upload(model):
    """Development-only CSV upload (NEFTY_ALLOW_UPLOAD=1)."""
    st.divider()
    uploaded = st.file_uploader("Flow CSV", type=["csv"])
    use_upload = st.button("CSV 적용", disabled=uploaded is None, width="stretch")
    headers = st.context.headers
    through_https = headers.get("X-Forwarded-Proto") == "https" or headers.get("Origin", "").startswith("https://")
    with st.expander("CSV 대체 업로드", expanded=through_https):
        st.caption(f"UTF-8 CSV · 최대 {MAX_CSV_MB}MB")
        session_csv = select_session_csv()
    if not (use_upload or session_csv is not None):
        return
    try:
        source, name = (uploaded, uploaded.name) if use_upload else session_csv_source(session_csv)
        flows = read_flows(source, model.features)
    except (OSError, ValueError) as error:
        st.error(f"CSV 입력 오류 — {error}")
    else:
        st.session_state["flows"] = flows
        st.session_state["source_name"] = name
        reset_replay()


def main():
    st.set_page_config(page_title="네프티파이", layout="wide")
    st.html(ROOT / "dashboard.css")
    st.html(
        '<header class="nefty-header"><h1>네프티파이</h1>'
        '<p>네트워크 Flow 관제</p></header>'
    )
    try:
        model = load_model(dashboard_model_profile())
    except (OSError, ValueError, KeyError) as error:
        st.error(f"탐지 모델 로드 실패 — {error}")
        return
    if st.session_state.get("active_run_id") != model.run["run_id"]:
        reset_replay()
        st.session_state.pop("flows", None)
        st.session_state.pop("source_name", None)
        st.session_state["active_run_id"] = model.run["run_id"]

    with st.sidebar:
        st.header("탐지 설정")
        st.caption(f"LightGBM · {model.run['run_id']}")
        threshold = st.slider("공격 의심 기준 (%)", WARNING_THRESHOLD, 100, BASELINE_THRESHOLD)
        if threshold > WARNING_THRESHOLD:
            st.caption(f"주의 {WARNING_THRESHOLD}% 이상, {threshold}% 미만 · 정상 {WARNING_THRESHOLD}% 미만")
        else:
            st.caption(f"정상 {WARNING_THRESHOLD}% 미만")
        if st.button("초기화", width="stretch", icon=":material/restart_alt:", help="현재 분석 기록과 입력 초기화"):
            reset_replay()
            st.session_state.pop("flows", None)
            st.session_state.pop("source_name", None)
        if ALLOW_UPLOAD:
            render_upload(model)

    interval = REPLAY_INTERVAL if st.session_state["running"] else None
    st.fragment(render_replay, run_every=interval)(threshold)


if __name__ == "__main__":
    main()
