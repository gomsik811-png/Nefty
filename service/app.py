"""Nefty local dashboard connected to the team's split_v2 LightGBM run."""

from pathlib import Path
from time import monotonic

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lightgbm.basic import LightGBMError

from csv_picker import MAX_CSV_MB, select_session_csv, session_csv_source
from inference import CLASS_NAMES, SCORE_COLUMNS, FlowModel, read_flows


ROOT = Path(__file__).resolve().parent
SAMPLE_PATH = ROOT / "valid_replay_sample.csv"
BASELINE_THRESHOLD = 70
WARNING_THRESHOLD = 40
REPLAY_INTERVAL = 1.0
FLOWS_PER_GROUP = 10
TREND_WINDOW = 10
TIMELINE_LIMIT = 120
TYPE_COLORS = ["#8498ae", "#5a9ef0", "#28c4a3", "#f0ad5a", "#b28bf1"]
SCORE_FORMAT = ".6%"
HISTORY_ROW_HEIGHT = 37


@st.cache_resource
def load_model():
    return FlowModel.load(ROOT / "artifacts")


def risk_status(scores, threshold):
    return np.select(
        [scores.ge(threshold / 100), scores.ge(WARNING_THRESHOLD / 100)],
        ["공격 의심", "주의"],
        default="정상 후보",
    )


def advance_replay(count=1):
    flows = st.session_state["flows"]
    start = st.session_state["cursor"]
    stop = min(start + count, len(flows))
    if start == stop:
        return
    try:
        history = load_model().predict(flows.iloc[start:stop])
    except (LightGBMError, ValueError) as error:
        st.session_state["replay_error"] = f"모델 예측 중 오류가 발생했어요. {error}"
        st.session_state["running"] = False
        return
    st.session_state["history"].append(history)
    st.session_state["cursor"] = stop
    st.session_state.pop("replay_error", None)
    if stop == len(flows):
        st.session_state["running"] = False


def summarize(history):
    labels = history["실제 유형"]
    predicted = history["예측 유형"]
    actual_counts = labels.value_counts().reindex(CLASS_NAMES, fill_value=0)
    matches = labels[labels.eq(predicted)].value_counts().reindex(CLASS_NAMES, fill_value=0)
    output = pd.DataFrame({
        "유형": CLASS_NAMES,
        "예측 건수": predicted.value_counts().reindex(CLASS_NAMES, fill_value=0).to_numpy(),
    })
    if actual_counts.sum():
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


def recent_alerts(result):
    window = result["현재 판정"].eq("공격 의심").astype(int).rolling(TREND_WINDOW, min_periods=1)
    return result.assign(
        **{
            "공격 의심 비율": window.mean(),
            "집계 대상": window.count().astype(int),
            "공격 의심 건수": window.sum().astype(int),
        }
    )


def render_trend_chart(result, threshold, axis_title):
    columns = ["replay_order", "현재 판정", "예측 유형", "공격 점수"]
    context = result.loc[:, columns].tail(TIMELINE_LIMIT + TREND_WINDOW - 1)
    data = recent_alerts(context).tail(TIMELINE_LIMIT)
    latest = data.iloc[-1]
    st.html(
        f'<div class="nefty-trend-stat"><strong>{latest["공격 의심 비율"]:.0%}</strong>'
        f'<span>최근 {latest["집계 대상"]:,}건 중 {latest["공격 의심 건수"]:,}건 공격 의심</span></div>'
    )
    caption = f"각 지점까지 최근 {TREND_WINDOW}건 집계 · 공격 의심 기준 {threshold}%"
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


def render_type_chart(result, axis_title):
    chart = alt.Chart(grouped_type_counts(result)).mark_bar().encode(
        x=alt.X(
            "순번 구간:O", title=axis_title,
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
    st.caption(f"재생 순서대로 {FLOWS_PER_GROUP}건씩 집계")
    show_chart(chart.properties(height=300))


def render_attack_chart(result, threshold, axis_title):
    chart_data = result[["replay_order", "예측 유형", "공격 점수"]]
    x_axis = alt.X("replay_order:Q", title=axis_title, axis=alt.Axis(tickMinStep=1))
    dots = alt.Chart(chart_data).mark_circle(size=67, opacity=0.82, color="#5a9ef0").encode(
        x=x_axis,
        y=alt.Y("공격 점수:Q", title="공격 점수 (%)", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("replay_order:Q", title="재생 순번", format="d"), "예측 유형:N",
                 alt.Tooltip("공격 점수:Q", format=SCORE_FORMAT)],
    )
    line = alt.Chart(pd.DataFrame({"공격 의심 기준": [threshold / 100]})).mark_rule(
        color="#f0ad5a", strokeDash=[5, 4]
    ).encode(y="공격 의심 기준:Q", tooltip=[alt.Tooltip("공격 의심 기준:Q", format=".0%")])
    st.caption(f"점선은 현재 공격 의심 기준 {threshold}%예요.")
    show_chart((dots + line).properties(height=300))


def render_flow_detail(result):
    st.subheader("Flow 상세")
    indexed = result.set_index("replay_order")
    scores = result[SCORE_COLUMNS].to_numpy()
    default_index = int(np.partition(scores, -2, axis=1)[:, -2].argmax())
    selected = st.selectbox(
        "Flow 선택", indexed.index, index=default_index, key="detail_flow",
        format_func=lambda order: f"#{order:,.0f} · {indexed.at[order, '예측 유형']}",
    )
    flow = indexed.loc[selected]
    top_two = flow[SCORE_COLUMNS].sort_values(ascending=False, kind="stable").head(2)
    status_color = {"공격 의심": "red", "주의": "orange", "정상 후보": "gray"}
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.badge(flow["현재 판정"], color=status_color[flow["현재 판정"]])
        st.markdown(f"공격 점수 **{flow['공격 점수']:{SCORE_FORMAT}}**")
    for caption, (name, score) in zip(("예측 유형", "다음 후보"), top_two.items()):
        st.markdown(f"{caption} · **{name.removesuffix(' 점수')} {score:{SCORE_FORMAT}}**")
        st.progress(float(score))
    if pd.notna(flow["실제 유형"]):
        st.caption(f"실제 유형 · {flow['실제 유형']}")


def render_history(history, threshold):
    result = history.copy()
    score = result["공격 점수"]
    result["70% 기준 판정"] = risk_status(score, BASELINE_THRESHOLD)
    result["현재 판정"] = risk_status(score, threshold)
    result["현재 기준 (%)"] = threshold
    changed = result["70% 기준 판정"].ne(result["현재 판정"])

    with st.container(key="nefty_summary"):
        total, alerts, warning, normal = st.columns(4, gap="small")
        total.metric("분석한 Flow", f"{len(result):,}건", border=True)
        alerts.metric("공격 의심", f"{result['현재 판정'].eq('공격 의심').sum():,}건", border=True)
        warning.metric("주의", f"{result['현재 판정'].eq('주의').sum():,}건", border=True)
        normal.metric("정상 후보", f"{result['현재 판정'].eq('정상 후보').sum():,}건", border=True)

    with st.container(key="nefty_analysis"):
        chart_column, detail_column = st.columns([2.1, 1], gap="small")
        order_title = "시연 순번" if st.session_state["is_sample"] else "재생 순번"
        with chart_column, st.container(border=True, key="nefty_plot"):
            st.subheader("공격 흐름")
            mode = st.segmented_control(
                "그래프 보기", ("공격 의심 추이", "유형별 건수", "개별 공격 점수"),
                default="공격 의심 추이", label_visibility="collapsed", key="graph_mode",
            )
            if mode == "개별 공격 점수":
                render_attack_chart(result, threshold, order_title)
            elif mode == "유형별 건수":
                render_type_chart(result, order_title)
            else:
                render_trend_chart(result, threshold, order_title)
        with detail_column, st.container(border=True, key="nefty_detail"):
            render_flow_detail(result)

    visible = [
        "replay_order", "timestamp", "Duration", "Number", "실제 유형", "예측 유형",
        "공격 점수", "70% 기준 판정", "현재 판정", *SCORE_COLUMNS,
    ]
    result["timestamp"] = result["timestamp"].astype("string").fillna("기록 없음")
    columns = {
        "replay_order": st.column_config.NumberColumn("재생 순번"),
        "timestamp": st.column_config.TextColumn("수집 시각"),
        "Duration": st.column_config.NumberColumn("Flow 지속 (초)", format="%.3f"),
        "Number": st.column_config.NumberColumn("패킷 수"),
    }
    score_columns = ["공격 점수", *SCORE_COLUMNS]
    table = result.loc[:, visible].copy()
    table[score_columns] *= 100
    for key in score_columns:
        columns[key] = st.column_config.NumberColumn(f"{key} (%)", format="%.6f%%")

    st.subheader("분석 기록")
    full_tab, summary_tab, changed_tab = st.tabs(["전체 Flow", "유형별 집계", "판정 변경"])
    with full_tab:
        st.dataframe(table, hide_index=True, row_height=HISTORY_ROW_HEIGHT, column_config=columns)
    with summary_tab:
        summary = summarize(result)
        if "재현율" in summary:
            st.caption("실제 라벨이 있는 분석 기록의 유형별 재현율")
        st.dataframe(
            summary, hide_index=True, row_height=HISTORY_ROW_HEIGHT,
            column_config={"재현율": st.column_config.NumberColumn(format="percent")},
        )
    with changed_tab:
        st.caption(f"70% 기준과 판정이 다른 Flow {changed.sum():,}건")
        st.dataframe(table.loc[changed], hide_index=True, row_height=HISTORY_ROW_HEIGHT, column_config=columns)

    st.download_button(
        "분석 이력 CSV 다운로드",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name="nefty_lightgbm_history.csv",
        mime="text/csv",
        on_click="ignore",
    )


def render_replay(threshold):
    size = len(st.session_state["flows"])
    if st.session_state["running"] and monotonic() >= st.session_state["next_tick"]:
        advance_replay()
        st.session_state["next_tick"] = monotonic() + REPLAY_INTERVAL
        if not st.session_state["running"]:
            st.rerun()

    cursor = st.session_state["cursor"]
    running = st.session_state["running"]
    finished = cursor == size
    ready = cursor == 0 and not running
    panel = "nefty_replay_ready" if ready else "nefty_replay"
    with st.container(border=True, key=panel, gap="medium" if ready else "small"):
        if ready:
            source, actions = st.container(gap="small"), st.container()
        else:
            source, actions = st.columns([1, 1.65], gap="small", vertical_alignment="center")
        with source:
            st.subheader("Flow 재생")
            st.text(st.session_state["source_name"])
        with actions, st.container(horizontal=True, gap="medium" if ready else "small"):
            if st.button("일시정지" if running else "자동 재생", disabled=finished, type="primary"):
                st.session_state["running"] = not running
                if not running:
                    st.session_state["next_tick"] = monotonic()
                st.rerun()
            st.button("다음 Flow", disabled=running or finished, on_click=advance_replay)
            st.button("전체 분석", disabled=running or finished, on_click=advance_replay, args=(size - cursor,))
            if not ready and st.button("처음으로"):
                reset_replay()
                st.rerun()

        status = (
            "재생 완료" if cursor == size
            else "재생 중" if st.session_state["running"]
            else "대기 중" if cursor
            else "재생 준비"
        )
        progress_text = f"재생 준비 · {size:,}건" if ready else f"{status} · {cursor:,} / {size:,}건"
        if cursor:
            last = st.session_state["history"][-1].iloc[-1]
            progress_text += f" · 최근 Flow #{last['replay_order']:,.0f} {last['예측 유형']}"
        st.progress(cursor / size, text=progress_text)
        if "replay_error" in st.session_state:
            st.error(st.session_state["replay_error"])

    if cursor:
        history = pd.concat(st.session_state["history"], ignore_index=True)
        render_history(history, threshold)


def reset_replay():
    st.session_state["cursor"] = 0
    st.session_state["running"] = False
    st.session_state["history"] = []
    st.session_state.pop("detail_flow", None)
    st.session_state.pop("replay_error", None)


def main():
    st.set_page_config(page_title="네프티파이", layout="wide")
    st.html(ROOT / "dashboard.css")
    st.html(
        '<header class="nefty-header"><h1>네프티파이</h1>'
        '<p>LightGBM 실제 추론 · raw 전처리 · 정상과 공격 4종 분류</p></header>'
    )
    try:
        model = load_model()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"LightGBM 모델을 불러올 수 없어요. {error}")
        return

    with st.sidebar:
        st.header("분석 설정")
        st.caption(f"학습 결과 {model.run['run_id']} · split_v2")
        use_sample = st.button("검증 샘플 불러오기", type="primary", width="stretch")
        uploaded = st.file_uploader("Flow CSV", type=["csv"])
        use_upload = st.button("업로드한 CSV 불러오기", disabled=uploaded is None, width="stretch")
        headers = st.context.headers
        through_https = headers.get("X-Forwarded-Proto") == "https" or headers.get("Origin", "").startswith("https://")
        with st.expander("CSV 대체 업로드", expanded=through_https):
            st.caption(f"일반 업로드가 실패할 때 사용해요. UTF-8 CSV · 최대 {MAX_CSV_MB}MB")
            session_csv = select_session_csv()
        threshold = st.slider("공격 의심 기준 (%)", WARNING_THRESHOLD, 100, BASELINE_THRESHOLD)
        st.caption(f"공격 의심 기준보다 낮고 {WARNING_THRESHOLD}% 이상이면 주의로 표시해요.")

    if use_sample or use_upload or session_csv is not None:
        try:
            if use_sample:
                source, source_name = SAMPLE_PATH, "split_v2 검증 샘플"
            elif use_upload:
                source, source_name = uploaded, uploaded.name
            else:
                source, source_name = session_csv_source(session_csv)
            flows = read_flows(source, model.features)
        except (OSError, ValueError) as error:
            st.error(f"CSV를 불러올 수 없어요. {error}")
        else:
            st.session_state["flows"] = flows
            st.session_state["source_name"] = source_name
            st.session_state["is_sample"] = use_sample
            reset_replay()

    if "flows" not in st.session_state:
        with st.container(border=True, key="nefty_replay_ready", gap="small"):
            st.subheader("Flow 재생")
            st.write("분석 설정에서 검증 샘플을 불러오거나 Flow CSV를 업로드해 주세요.")
        return
    if st.session_state["is_sample"]:
        st.caption("검증용 Flow 100건 · 유형별 20건 · 시연용 순서로 섞었어요.")
    interval = REPLAY_INTERVAL if st.session_state["running"] else None
    st.fragment(render_replay, run_every=interval)(threshold)


if __name__ == "__main__":
    main()
