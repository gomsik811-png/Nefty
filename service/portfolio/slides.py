"""Build the presentation-style HTML for the project introduction page.

Every function returns an HTML string built from ``content.json`` and the
recorded replay summary. Text is escaped; ``**bold**`` is the only markup.
The module uses only the standard library so it can be tested and previewed
without Streamlit.
"""

import json
import math
import re
from html import escape

from portfolio.content import (
    ATTACK_STATE, NORMAL_STATE, WARMUP_STATE, attack_ranges, state_timeline, top_features, transition_text,
)

BOLD = re.compile(r"\*\*(.+?)\*\*")
NO_BREAK = re.compile(r"(\b[A-Z]{1,2}-\d{2}\b|#[\d,]+–#[\d,]+)")


def text(value) -> str:
    """Escape a value; a newline in content.json is a line break between sentences."""
    html = escape(str(value)).replace("\n", "<br>")
    # Keep a "·" separator at the end of the line, and codes like D-01 and ranges like #12–#55 on one line.
    html = html.replace(" · ", "\u00a0· ")
    return NO_BREAK.sub(r'<span class="pf-nobr">\1</span>', html)


def rich(value) -> str:
    return BOLD.sub(r"<b>\1</b>", text(value))


# Run IDs and split names are team-internal; the page shows the general names.
MODEL_NAMES = {"0753": "LightGBM 최종 모델", "0746": "LightGBM 1차 모델"}


def model_name(run_id: str) -> str:
    return next((name for key, name in MODEL_NAMES.items() if f"-{key}_" in run_id), "LightGBM 모델")


def plain_source(value: str) -> str:
    return re.sub(r"split_v\d+ train", "학습 데이터", str(value))


def anchor(slide_id: str) -> str:
    return f"pf-{slide_id}"


def type_colors(content: dict) -> dict[str, str]:
    return {item["name"]: item["color"] for item in content["types"]}


# ── shared pieces ──────────────────────────────────────────────────────────


def stat_html(stat: dict, extra_class: str = "") -> str:
    note = f'<div class="pf-stat-note">{text(stat["note"])}</div>' if stat.get("note") else ""
    # st.html removes SVG, so the ring is a CSS conic gradient.
    ring = f'<div class="pf-ring" style="--share:{float(stat["ring"]):g}" aria-hidden="true"></div>' if "ring" in stat else ""
    return (
        f'<div class="pf-stat {extra_class}">{ring}<div class="pf-stat-text">'
        f'<div class="pf-stat-value">{text(stat["value"])}</div>'
        f'<div class="pf-stat-label">{text(stat["label"])}</div>{note}'
        f'<div class="pf-stat-source">{text(stat["source"])}</div></div></div>'
    )


def callout_html(value: str) -> str:
    return f'<p class="pf-callout">{rich(value)}</p>' if value else ""


def evidence_html(evidence: dict | None) -> str:
    if not evidence:
        return ""
    parts = []
    table = evidence.get("table")
    if table:
        head = "".join(f"<th>{text(cell)}</th>" for cell in table["head"])
        rows = "".join(
            "<tr>" + "".join(f"<td>{rich(cell)}</td>" for cell in row) + "</tr>" for row in table["rows"]
        )
        parts.append(f'<div class="pf-table-wrap"><table class="pf-table"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>')
    items = evidence.get("items") or []
    if items:
        parts.append("<ul>" + "".join(f"<li>{rich(item)}</li>" for item in items) + "</ul>")
    return (
        f'<details class="pf-evidence"><summary>{text(evidence.get("title", "근거 보기"))}</summary>'
        f'<div class="pf-evidence-body">{"".join(parts)}</div></details>'
    )


def missing_html(message: str) -> str:
    return f'<p class="pf-missing">{text(message)}</p>'


def slide_head_html(number: int, total: int, slide: dict, title: str | None = None) -> str:
    lead = f'<p class="pf-lead">{rich(slide["lead"])}</p>' if slide.get("lead") else ""
    deck = f'<span class="pf-deck">발표 {text(slide["deck_pages"])}</span>' if slide.get("deck_pages") else ""
    return (
        f'<header class="pf-head" id="{anchor(slide["id"])}">'
        f'<div class="pf-kicker"><span class="pf-no">{number:02d}<small> / {total:02d}</small></span>'
        f'<span class="pf-chapter">{text(slide["chapter"])}</span>'
        f'{deck}</div>'
        f'<h2 class="pf-title">{text(title or slide["title"])}</h2>{lead}</header>'
    )


def slide_tail_html(slide: dict) -> str:
    return evidence_html(slide.get("evidence")) + f'<footer class="pf-source">출처 · {text(slide["source"])}</footer>'


# ── cover and navigation ───────────────────────────────────────────────────

# Flow lines that converge on the detector: (top in % of the art box, colour, delay in s).
_FLOW_LINES = [
    (6, "#8498ae", 0.0), (22, "#5a9ef0", 0.6), (38, "#8498ae", 1.3),
    (62, "#28c4a3", 0.3), (78, "#f0ad5a", 0.9), (94, "#b28bf1", 1.7),
]
_ART_WIDTH, _ART_HEIGHT, _CORE_X = 26.0, 19.0, 0.72


def cover_art_html() -> str:
    """Draw packet flows with rotated CSS lines, because st.html removes SVG."""
    core_x, core_y = _ART_WIDTH * _CORE_X, _ART_HEIGHT / 2
    lines = []
    for top, color, delay in _FLOW_LINES:
        y = _ART_HEIGHT * top / 100
        length = math.hypot(core_x, core_y - y)
        angle = math.degrees(math.atan2(core_y - y, core_x))
        lines.append(
            f'<i class="pf-flow" style="top:{y:.2f}rem;width:{length:.2f}rem;'
            f'transform:rotate({angle:.2f}deg);--flow:{color};animation-delay:-{delay}s"></i>'
        )
    return (
        f'<div class="pf-cover-art" aria-hidden="true">{"".join(lines)}'
        '<b class="pf-core-ring"></b><b class="pf-core"></b>'
        '<i class="pf-out pf-out-ok"></i><i class="pf-out pf-out-alert"></i></div>'
    )


def cover_html(content: dict) -> str:
    cover = content["cover"]
    kpis = "".join(stat_html(kpi, "pf-kpi") for kpi in cover["kpis"])
    return (
        f'<div class="pf-cover" id="pf-top">{cover_art_html()}'
        f'<p class="pf-eyebrow">{text(cover["eyebrow"])}</p>'
        f'<h1 class="pf-brand">{text(cover["brand"])}</h1>'
        f'<p class="pf-cover-title">{text(cover["title"])}</p>'
        f'<p class="pf-cover-lead">{text(cover["lead"])}</p>'
        f'<div class="pf-kpis">{kpis}</div></div>'
    )


def cover_footer_html(content: dict) -> str:
    return f'<p class="pf-disclaimer">{text(content["cover"]["disclaimer"])}</p>'


def dot_nav_html(content: dict) -> str:
    links = ['<a href="#pf-top" data-label="표지"></a>']
    links += [
        f'<a href="#{anchor(slide["id"])}" data-label="{text(slide["chapter"])}"></a>'
        for slide in content["slides"]
    ]
    return f'<nav class="pf-dots" aria-label="슬라이드 바로가기">{"".join(links)}</nav>'


# ── slide bodies ───────────────────────────────────────────────────────────


def background_body(slide: dict, content: dict) -> str:
    groups = "".join(
        f'<div class="pf-group"><h3>{text(group["title"])}</h3>'
        f'<div class="pf-group-stats">{"".join(stat_html(stat) for stat in group["stats"])}</div></div>'
        for group in slide["groups"]
    )
    return f'<div class="pf-grid pf-grid-2">{groups}</div>{callout_html(slide.get("callout", ""))}'


def goals_body(slide: dict, content: dict) -> str:
    cards = []
    for goal in slide["goals"]:
        result = goal["result"]
        pending = f'<p class="pf-pending">{text(goal["pending"])}</p>' if goal.get("pending") else ""
        cards.append(
            '<article class="pf-card pf-goal">'
            f'<div class="pf-goal-name">{text(goal["name"])}<small>{text(goal["name_en"])}</small></div>'
            f'<p class="pf-goal-target">{text(goal["goal"])}</p>'
            f'<p class="pf-goal-why">{text(goal["why"])}</p>'
            f'<p class="pf-chip">{text(goal["metric"])}</p>'
            '<div class="pf-goal-arrow" aria-hidden="true">결과</div>'
            f'{stat_html(result, "pf-goal-result")}{pending}</article>'
        )
    return f'<div class="pf-grid pf-grid-3">{"".join(cards)}</div>'


def bar_html(share: float, color: str = "") -> str:
    style = f"width:{share:g}%" + (f";background:{color}" if color else "")
    return f'<div class="pf-bar"><i style="{style}"></i></div>'


def data_body(slide: dict, content: dict) -> str:
    steps = []
    for index, step in enumerate(slide["steps"], start=1):
        bar = bar_html(step["share"]) if "share" in step else '<div class="pf-bar pf-bar-empty"></div>'
        steps.append(
            f'<li class="pf-step"><span class="pf-step-no">{index}</span>'
            f'<div class="pf-step-label">{text(step["label"])}</div>'
            f'<div class="pf-step-value">{text(step["value"])}</div>{bar}'
            f'<div class="pf-step-note">{text(step["note"])}</div>'
            f'<div class="pf-stat-source">{text(step["source"])}</div></li>'
        )
    colors = type_colors(content)
    segments = "".join(
        f'<i style="width:{part["share"]:g}%;background:{colors[part["type"]]}" title="{text(part["type"])} {part["share"]:g}%"></i>'
        for part in slide["composition"]
    )
    legend = "".join(
        f'<span><i style="background:{colors[part["type"]]}"></i>{text(part["type"])} <b>{part["share"]:g}%</b></span>'
        for part in slide["composition"]
    )
    return (
        f'<ol class="pf-steps">{"".join(steps)}</ol>'
        f'<div class="pf-card pf-composition"><h3>{text(slide["composition_title"])}</h3>'
        f'<div class="pf-stack">{segments}</div><div class="pf-legend">{legend}</div>'
        f'<div class="pf-stat-source">{text(slide["composition_source"])}</div></div>'
    )


def decisions_body(slide: dict, content: dict) -> str:
    cards = []
    for decision in slide["decisions"]:
        rejected = (
            f'<p class="pf-rejected"><span>검토했지만 버림</span>{text(decision["rejected"])}</p>'
            if decision.get("rejected") else ""
        )
        cards.append(
            f'<article class="pf-card pf-decision"><h3>{text(decision["title"])}</h3>'
            f'<p>{text(decision["detail"])}</p>{rejected}</article>'
        )
    return f'<div class="pf-grid pf-grid-decisions">{"".join(cards)}</div>{callout_html(slide.get("callout", ""))}'


def models_body(slide: dict, content: dict) -> str:
    head = "".join(
        f'<th class="{"pf-num" if index else ""}">{text(name)}</th>' for index, name in enumerate(slide["columns"])
    )
    rows = []
    for candidate in slide["candidates"]:
        tag = f'<span class="pf-tag">{text(candidate["tag"])}</span>' if candidate.get("tag") else ""
        best = ' class="pf-best"' if candidate.get("tag") == "최종" else ""
        rows.append(
            f'<tr{best}><td>{text(candidate["name"])}{tag}</td>'
            f'<td class="pf-num">{text(candidate["f1"])}</td>'
            f'<td class="pf-num">{text(candidate["false_positive"])}</td>'
            f'<td class="pf-num">{text(candidate["p95"])}</td></tr>'
        )
    rules = "".join(
        f'<li><span class="pf-rule-step">{text(rule["step"])}</span><b>{text(rule["result"])}</b>'
        f'<span class="pf-rule-detail">{text(rule["detail"])}</span></li>'
        for rule in slide["rules"]
    )
    return (
        '<div class="pf-card pf-table-card"><div class="pf-table-wrap"><table class="pf-table pf-models">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        f'<p class="pf-table-note">{text(slide["table_note"])}</p></div>'
        f'<ol class="pf-rules">{rules}</ol>{callout_html(slide.get("callout", ""))}'
    )


def lineup_body(slide: dict, content: dict) -> str:
    """Five algorithms trained under the same conditions, with the selection rules applied."""
    head = "".join(
        f'<th class="{"pf-num" if index else ""}">{text(name)}</th>' for index, name in enumerate(slide["columns"])
    )
    rows = []
    for row in slide["rows"]:
        tag = f'<span class="pf-tag">{text(row["tag"])}</span>' if row.get("tag") else ""
        out = f'<small class="pf-out-reason">{text(row["out"])}</small>' if row.get("out") else ""
        best = set(row.get("best", []))
        cells = "".join(
            f'<td class="pf-num{" pf-lead-value" if index in best else ""}">{text(value)}</td>'
            for index, value in enumerate(row["values"], start=1)
        )
        state = "pf-best" if row.get("pick") else "pf-out" if row.get("out") else ""
        rows.append(f'<tr class="{state}"><td>{text(row["name"])}{tag}{out}</td>{cells}</tr>')
    rules = "".join(
        f'<li><span class="pf-rule-step">{text(rule["step"])}</span><b>{text(rule["result"])}</b>'
        f'<span class="pf-rule-detail">{text(rule["detail"])}</span></li>'
        for rule in slide["rules"]
    )
    return (
        '<div class="pf-card pf-table-card"><div class="pf-table-wrap"><table class="pf-table pf-models pf-lineup">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        f'<p class="pf-table-note">{text(slide["table_note"])}</p></div>'
        f'<ol class="pf-rules">{rules}</ol>{callout_html(slide.get("callout", ""))}'
    )


def performance_body(slide: dict, content: dict) -> str:
    colors = type_colors(content)
    headline = "".join(stat_html(stat, "pf-kpi") for stat in slide["headline"])
    recall = "".join(
        f'<div class="pf-recall-row"><span>{text(row["type"])}</span>{bar_html(row["value"], colors[row["type"]])}'
        f'<b>{row["value"]:.2f}%</b></div>'
        for row in slide["recall"]
    )
    errors = slide["errors"]
    error_bar = "".join(
        f'<i style="width:{part["count"] / errors["total"] * 100:.2f}%;background:{part["color"]}" '
        f'title="{text(part["label"])} {part["count"]:,}"></i>'
        for part in errors["parts"]
    )
    error_legend = "".join(
        f'<span><i style="background:{part["color"]}"></i>{text(part["label"])} <b>{part["count"]:,}</b></span>'
        for part in errors["parts"]
    )
    speed = "".join(stat_html(stat, "pf-mini") for stat in slide["speed"])
    return (
        f'<div class="pf-kpis pf-kpis-4">{headline}</div>'
        '<div class="pf-grid pf-grid-2">'
        f'<div class="pf-card"><h3>{text(slide["recall_title"])}</h3><div class="pf-recall">{recall}</div>'
        '<p class="pf-axis">막대는 0–100% 기준</p></div>'
        f'<div class="pf-card"><h3>{text(errors["title"])}</h3><div class="pf-stack">{error_bar}</div>'
        f'<div class="pf-legend">{error_legend}</div><p class="pf-axis">{text(errors["note"])}</p>'
        f'<h3 class="pf-subhead">{text(slide["speed_title"])}</h3><div class="pf-minis">{speed}</div></div>'
        '</div>'
    )


def compare_body(slide: dict, content: dict) -> str:
    models = slide["models"]
    head = '<th>항목</th>' + "".join(
        f'<th class="{"pf-current" if model["current"] else ""}"><span class="pf-compare-role">{text(model["role"])}</span>'
        f'<b>{text(model["run_id"])}</b><small>{text(model["split"])}</small></th>'
        for model in models
    )
    rows = []
    for row in slide["rows"]:
        cells = "".join(
            f'<td class="pf-num{" pf-current" if model["current"] else ""}">{text(value)}</td>'
            for model, value in zip(models, row["values"])
        )
        key = ' class="pf-key"' if row.get("key") else ""
        rows.append(f'<tr{key}><td>{text(row["label"])}</td>{cells}</tr>')
    notes = "".join(f"<li>{rich(note)}</li>" for note in slide["notes"])
    return (
        '<div class="pf-card pf-table-card"><div class="pf-table-wrap"><table class="pf-table pf-compare">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>'
        f'<ul class="pf-notes">{notes}</ul>'
    )


TYPE_NAMES = {"Normal": "정상", "DDoS": "DDoS", "DoS": "DoS", "Reconnaissance": "정찰·스캔", "Mirai": "Mirai"}


def strongest_type(row: dict) -> tuple[str, float] | None:
    scored = [(name, value) for name, value in row["by_type"].items() if value is not None]
    if not scored:
        return None
    name, value = max(scored, key=lambda item: abs(item[1]))
    return TYPE_NAMES.get(name, name), value


def correlation_list_html(slide: dict, correlation: dict) -> str:
    notes = slide["feature_notes"]
    items = []
    for rank, row in enumerate(top_features(correlation, slide["top_count"]), start=1):
        strongest = strongest_type(row)
        type_text = f"{strongest[0]} {strongest[1]:+.2f}" if strongest else "—"
        attack = f"{row['r_attack']:+.2f}" if row["r_attack"] is not None else "—"
        items.append(
            f'<li><span class="pf-corr-rank">{rank}</span>'
            f'<div class="pf-corr-name"><code>{text(row["feature"])}</code>'
            f'<span>{text(notes.get(row["feature"], ""))}</span></div>'
            f'<div class="pf-corr-bar">{bar_html(row["eta"] * 100)}</div><b class="pf-corr-value">{row["eta"]:.3f}</b>'
            f'<div class="pf-corr-meta"><span>공격 여부 r <b>{attack}</b></span><span>가장 관련 큰 유형 <b>{text(type_text)}</b></span></div></li>'
        )
    return (
        f'<ol class="pf-corr">{"".join(items)}</ol>'
        f'<p class="pf-axis">상관비 η (0–1) · 막대는 0–1 기준 · {text(plain_source(correlation["source"]))}</p>'
    )


def columns_body(slide: dict, content: dict, correlation: dict | None = None) -> str:
    areas = "".join(
        f'<li><div class="pf-area-name">{text(area["name"])}<span>{len(area["columns"])}</span></div>'
        f'<p>{text(area["meaning"])}</p></li>'
        for area in slide["areas"]
    )
    total = sum(len(area["columns"]) for area in slide["areas"])
    if correlation is None:
        top = (
            f'<div class="pf-pending-card"><p>{text(slide["pending"])}</p>'
            f'<p class="pf-axis">{text(slide["pending_how"])}</p></div>'
        )
    else:
        top = correlation_list_html(slide, correlation)
    importance = "".join(
        f'<li><code>{text(item["feature"])}</code><b>{text(item["share"])}</b><span>{text(item["note"])}</span></li>'
        for item in slide["importance"]
    )
    importance_card = (
        f'<div class="pf-card pf-importance"><h3>{text(slide["importance_title"])}</h3><ul>{importance}</ul>'
        f'<p class="pf-stat-source">{text(slide["importance_source"])}</p></div>'
    )
    notes = "".join(f"<li>{rich(note)}</li>" for note in slide.get("result_notes", []))
    # With results, the notes already name the top gain columns; the full list moves to the evidence.
    lower = f'<ul class="pf-callout pf-result-notes">{notes}</ul>' if correlation is not None and notes else importance_card
    return (
        '<div class="pf-grid pf-columns">'
        f'<div class="pf-card"><h3>모델 입력 특성 {total}개</h3><ul class="pf-areas">{areas}</ul></div>'
        f'<div class="pf-card"><h3>{text(slide["top_title"])}</h3>{top}</div></div>{lower}'
    )


def io_body(slide: dict, content: dict) -> str:
    cards = []
    for index, step in enumerate(slide["steps"]):
        points = "".join(f"<li>{text(point)}</li>" for point in step["points"])
        arrow = '<div class="pf-io-arrow" aria-hidden="true"></div>' if index else ""
        cards.append(
            f'{arrow}<article class="pf-card pf-io-card"><div class="pf-io-step">{text(step["step"])}'
            f'<small>{text(step["unit"])}</small></div><h3>{text(step["title"])}</h3><ul>{points}</ul>'
            f'<p class="pf-io-why"><span>왜</span>{text(step["why"])}</p></article>'
        )
    return f'<div class="pf-io">{"".join(cards)}</div>'


def features_body(slide: dict, content: dict) -> str:
    areas = "".join(
        f'<article class="pf-card pf-area"><h3>{text(area["name"])}</h3><ul class="pf-checks">'
        + "".join(f"<li>{text(item)}</li>" for item in area["items"])
        + "</ul></article>"
        for area in slide["areas"]
    )
    stack = "".join(
        f'<div class="pf-stack-row"><span>{text(group["name"])}</span>'
        + "".join(f'<em>{text(item)}</em>' for item in group["items"])
        + "</div>"
        for group in slide["stack"]
    )
    return (
        f'<div class="pf-grid pf-grid-4">{areas}</div>'
        f'<div class="pf-card pf-tech"><h3>기술 스택</h3>{stack}</div>'
        f'{callout_html(slide.get("scope", ""))}'
    )


def limits_body(slide: dict, content: dict) -> str:
    limits = "".join(f"<li>{text(item)}</li>" for item in slide["limits"])
    steps = "".join(f"<li>{text(item)}</li>" for item in slide["next"])
    return (
        '<div class="pf-grid pf-grid-2">'
        f'<article class="pf-card pf-limits"><h3>한계</h3><ul>{limits}</ul></article>'
        f'<article class="pf-card pf-next"><h3>다음 단계</h3><ul>{steps}</ul></article></div>'
    )


def outputs_html(outputs: list[str]) -> str:
    if not outputs:
        return ""
    return '<ul class="pf-member-outputs">' + "".join(f"<li>{rich(item)}</li>" for item in outputs) + "</ul>"


def team_body(slide: dict, content: dict) -> str:
    members = "".join(
        f'<article class="pf-card pf-member"><div class="pf-avatar">{text(member["name"][-2:])}</div>'
        f'<div class="pf-member-role">{text(member["role"])}</div><h3>{text(member["name"])}</h3>'
        f'<p>{text(member["work"])}</p>{outputs_html(member.get("outputs", []))}'
        f'<p class="pf-member-wbs">WBS {text(member["wbs"])}</p></article>'
        for member in slide["members"]
    )
    return f'<div class="pf-grid pf-grid-4">{members}</div><p class="pf-shared">{text(slide["shared"])}</p>'


SUPPLEMENT_MARK = "[보충]"
TAG_STYLES = {"보충": " pf-gloss-tag-sub", "상수": " pf-gloss-tag-warn"}
SUPPLEMENT_TEXT = re.compile(r"\s*(?:\(데이터 보고서 \[보충\]\)|\[보충\])")


def column_areas(content: dict) -> list[dict]:
    """Return the feature groups of the column slide, the single source of column meanings."""
    columns_slide = next(item for item in content["slides"] if item["id"] == "columns")
    notes = columns_slide["feature_notes"]
    return [dict(area, notes={name: notes[name] for name in area["columns"]}) for area in columns_slide["areas"]]


def glossary_body(slide: dict, content: dict) -> str:
    """Appendix: column-meaning tables for the feature groups named in the slide."""
    areas = {area["name"]: area for area in column_areas(content)}
    tags = {name: label for label, names in slide.get("tags", {}).items() for name in names}
    columns = []
    for column_names in slide["areas"]:
        cards = []
        for name in column_names:
            cards.append(glossary_card(areas[name], tags))
        columns.append(f'<div class="pf-gloss-col">{"".join(cards)}</div>')
    legend = "".join(f"<li>{rich(item)}</li>" for item in slide.get("legend", []))
    legend_html = f'<ul class="pf-gloss-legend">{legend}</ul>' if legend else ""
    return f'<div class="pf-gloss-grid">{"".join(columns)}</div>{legend_html}'


def glossary_card(area: dict, tags: dict) -> str:
    """One feature group as a card with a column → meaning table."""
    rows = []
    for column in area["columns"]:
        note = area["notes"][column]
        supplement = SUPPLEMENT_MARK in note
        meaning = text(SUPPLEMENT_TEXT.sub("", note).strip())
        badges = "".join(
            f'<span class="pf-gloss-tag{TAG_STYLES.get(kind, "")}">{text(kind)}</span>'
            for kind in ([tags[column]] if column in tags else []) + (["보충"] if supplement else [])
        )
        rows.append(f'<tr><td><code>{text(column)}</code></td><td>{meaning}{badges}</td></tr>')
    return (
        f'<article class="pf-card pf-gloss"><header><h3>{text(area["name"])}</h3>'
        f'<span class="pf-gloss-count">{len(area["columns"])}개</span></header>'
        f'<p class="pf-gloss-meaning">{text(area["meaning"])}</p>'
        f'<table class="pf-gloss-table"><tbody>{"".join(rows)}</tbody></table></article>'
    )


def refs_body(slide: dict, content: dict) -> str:
    items = []
    for ref in slide["refs"]:
        links = " ".join(
            f'<a href="{text(link["url"])}" target="_blank" rel="noopener noreferrer">{text(link["label"])} ↗</a>'
            for link in ref["links"]
        )
        items.append(
            f'<li><span class="pf-ref-id">{text(ref["id"])}</span><div><b>{text(ref["author"])}</b>'
            f'<span>{text(ref["title"])}</span></div><div class="pf-ref-links">{links}</div></li>'
        )
    repo = content["cover"]["repo_url"]
    return (
        f'<ol class="pf-refs">{"".join(items)}</ol>'
        f'<p class="pf-repo">코드 · <a href="{text(repo)}" target="_blank" rel="noopener noreferrer">{text(repo)}</a></p>'
    )


def wbs_body(slide: dict, content: dict) -> str:
    """Gantt table of the WBS: one row per task, one column per calendar day."""
    colors = {area["name"]: area["color"] for area in slide["areas"]}
    days = slide["days"]
    head = "".join(
        f'<th class="pf-wbs-day{" pf-wbs-off" if day.get("off") else ""}">{text(day["label"])}<small>{text(day["date"])}</small></th>'
        for day in days
    )
    rows = []
    for task in slide["tasks"]:
        marked = set(task["days"])
        cells = []
        for index, day in enumerate(days):
            off = " pf-wbs-off" if day.get("off") else ""
            if index in marked:
                ends = ("" if index - 1 in marked else " pf-wbs-start") + ("" if index + 1 in marked else " pf-wbs-end")
                cells.append(f'<td class="pf-wbs-cell{off}"><i class="pf-wbs-bar{ends}" style="background:{colors[task["area"]]}"></i></td>')
            else:
                cells.append(f'<td class="pf-wbs-cell{off}"></td>')
        owners = text(task["owner"]) + (f'<small> · {text(task["sub"])}</small>' if task["sub"] else "")
        rows.append(
            f'<tr><td class="pf-wbs-task" style="--area:{colors[task["area"]]}"><code>{text(task["id"])}</code>{text(task["name"])}</td>'
            f'<td class="pf-wbs-owner">{owners}</td>{"".join(cells)}</tr>'
        )
    legend = "".join(
        f'<li><i style="background:{area["color"]}"></i>{text(area["name"])}</li>' for area in slide["areas"]
    )
    return (
        f'<div class="pf-wbs-wrap"><table class="pf-wbs"><thead><tr><th>업무</th><th>주담당 · 부담당</th>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
        f'<ul class="pf-wbs-legend">{legend}<li class="pf-wbs-legend-off">주말 · 예비일</li></ul>'
    )


BODIES = {
    "background": background_body,
    "compare": compare_body,
    "goals": goals_body,
    "data": data_body,
    "decisions": decisions_body,
    "models": models_body,
    "lineup": lineup_body,
    "performance": performance_body,
    "io": io_body,
    "features": features_body,
    "limits": limits_body,
    "team": team_body,
    "glossary": glossary_body,
    "refs": refs_body,
    "wbs": wbs_body,
}


def slide_html(number: int, total: int, slide: dict, content: dict, correlation: dict | None = None) -> str:
    if slide["layout"] == "columns":
        body = columns_body(slide, content, correlation)
        if correlation is not None:
            slide = dict(slide, title=slide.get("result_title", slide["title"]),
                         source=f'{slide["source"]} · {plain_source(correlation["source"])}')
        tail = slide_tail_html(slide)
    else:
        body = BODIES[slide["layout"]](slide, content)
        tail = slide_tail_html(slide)
    return slide_head_html(number, total, slide) + f'<div class="pf-body">{body}</div>' + tail


# ── demo slide ─────────────────────────────────────────────────────────────


def demo_title(slide: dict, summary: dict | None) -> str:
    if summary is None:
        return slide["fallback_title"]
    ranges = attack_ranges(summary)
    if not ranges:
        return f"쇼핑몰 시나리오 {summary['total']}건을 재생했고 공격 진행 구간은 없었다"
    shown = ", ".join(f"#{first}–#{last}" for first, last in ranges)
    return f"쇼핑몰 시나리오 {summary['total']}건에서 공격 진행 구간을 {shown}로 표시했다"


def demo_stats_html(slide: dict, summary: dict | None) -> str:
    if summary is None:
        return missing_html(slide["missing"])
    source = "로컬 통합 검증 기록" if summary["generated_by"] == "record" else "시연 요약 생성 결과"
    source += f" · {model_name(summary['model_run_id'])}"
    stats = [
        {"value": f"{summary['total']:,}건", "label": "재생한 Flow", "note": "1초에 1건씩 재생", "source": source},
        {"value": f"{summary['suspect_count']:,}건", "label": "공격 의심",
         "note": f"공격 점수 {summary['threshold_percent']}% 이상", "source": source},
        {"value": f"{summary['type_match']:,} / {summary['labelled']:,}", "label": "유형 일치",
         "note": "실제 라벨과 예측 유형 비교", "source": source},
    ]
    return (
        f'<div class="pf-kpis">{"".join(stat_html(stat, "pf-kpi") for stat in stats)}</div>'
        f'<p class="pf-transitions">상태 전환 · {text(transition_text(summary))}</p>'
        f'<p class="pf-axis">{text(slide["player_note"])}</p>'
    )


def demo_head_html(number: int, total: int, slide: dict, summary: dict | None) -> str:
    return slide_head_html(number, total, slide, demo_title(slide, summary)) + demo_stats_html(slide, summary)


def demo_tail_html(slide: dict, summary: dict | None) -> str:
    source = slide["source"] if summary is None else (
        f"서비스 구현 기능 명세 · 로컬 통합 검증 기록 · 쇼핑몰 시나리오 {summary['total']:,}건 · {model_name(summary['model_run_id'])}"
    )
    return evidence_html(slide.get("evidence")) + f'<footer class="pf-source">출처 · {text(source)}</footer>'


def cta_note_html(slide: dict) -> str:
    return f'<p class="pf-cta-note">{rich(slide["cta_note"])}</p>'


PLAYER_STATE_COLORS = {
    WARMUP_STATE: "rgba(52, 195, 143, 0.35)",
    NORMAL_STATE: "#34c38f",
    ATTACK_STATE: "#ef6b5b",
}

_PLAYER_TEMPLATE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="color-scheme" content="dark">
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; background: #131e2c; color: #ecf3fb;
    font-family: "Pretendard", "Noto Sans KR", "Malgun Gothic", "Apple SD Gothic Neo", system-ui, sans-serif; }
  .player { padding: 20px 24px 16px; border: 1px solid #27384b; border-radius: 14px; height: 100vh;
    display: flex; flex-direction: column; gap: 12px; overflow: hidden; }
  .top { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  .badge { font-weight: 750; font-size: 1.15rem; padding: 6px 16px; border-radius: 999px;
    background: rgba(52,195,143,.16); color: #5fe0ad; border: 1px solid rgba(52,195,143,.45);
    transition: background .25s, color .25s, border-color .25s; }
  .badge.alert { background: rgba(239,107,91,.18); color: #ff9b8c; border-color: rgba(239,107,91,.6);
    box-shadow: 0 0 0 6px rgba(239,107,91,.08); }
  .meta { color: #afbed0; font-size: .98rem; }
  .meta b { color: #ecf3fb; font-variant-numeric: tabular-nums; }
  .spacer { flex: 1; }
  button { font: inherit; font-weight: 650; font-size: .95rem; border-radius: 8px; padding: 7px 16px; cursor: pointer;
    border: 1px solid #27384b; background: #1b2a3c; color: #ecf3fb; }
  button.primary { background: #22d3ee; border-color: #22d3ee; color: #06202a; }
  button:focus-visible { outline: 2px solid #4de3f5; outline-offset: 2px; }
  .strip { display: grid; grid-template-columns: repeat(var(--n), 1fr); gap: 3px; }
  .strip span { height: 54px; border-radius: 3px; background: #1d2b3d; }
  .strip span.now { outline: 2px solid #ecf3fb; outline-offset: 1px; }
  .strip span.warm { background: repeating-linear-gradient(135deg, rgba(52,195,143,.5) 0 4px, rgba(52,195,143,.18) 4px 8px); }
  .ticks { position: relative; height: 22px; font-size: .82rem; color: #8597ab; font-variant-numeric: tabular-nums; }
  .ticks span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
  .ticks span.first { transform: none; }
  .ticks span.last { transform: translateX(-100%); }
  .legend { display: flex; gap: 18px; flex-wrap: wrap; font-size: .86rem; color: #afbed0; }
  .legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
  .done { color: #afbed0; font-size: .95rem; min-height: 1.4em; }
  .done b { color: #4de3f5; }
  @media (prefers-reduced-motion: reduce) { .badge { transition: none; } }
</style></head>
<body><div class="player">
  <div class="top">
    <span class="badge" id="badge">재생 준비</span>
    <span class="meta">재생 <b id="count">0</b> / <b>__TOTAL__</b>건 · <span id="detail">최근 10건 기준 구간 상태</span></span>
    <span class="spacer"></span>
    <button class="primary" id="play" type="button">재생</button>
    <button id="reset" type="button">처음으로</button>
  </div>
  <div class="strip" id="strip" style="--n:__TOTAL__"></div>
  <div class="ticks" id="ticks"></div>
  <div class="legend">
    <span><i class="warm" style="background:repeating-linear-gradient(135deg, rgba(52,195,143,.5) 0 4px, rgba(52,195,143,.18) 4px 8px)"></i>정상 · 10건 모이기 전</span>
    <span><i style="background:__NORMAL__"></i>정상</span>
    <span><i style="background:__ATTACK__"></i>공격 진행 중</span>
  </div>
  <div class="done" id="done"></div>
</div>
<script>
const DATA = __DATA__;
const STEP_MS = 150;
const strip = document.getElementById("strip");
const cells = DATA.states.map((state, index) => {
  const cell = document.createElement("span");
  cell.title = "#" + DATA.orders[index] + " " + state;
  strip.appendChild(cell);
  return cell;
});
const ticks = document.getElementById("ticks");
DATA.ticks.forEach(([position, label], index) => {
  const tick = document.createElement("span");
  tick.style.left = ((position - 0.5) / DATA.states.length * 100) + "%";
  if (position === 1) tick.className = "first";
  if (position === DATA.states.length) tick.className = "last";
  tick.textContent = label;
  ticks.appendChild(tick);
});
const badge = document.getElementById("badge");
const count = document.getElementById("count");
const detail = document.getElementById("detail");
const done = document.getElementById("done");
const play = document.getElementById("play");
let cursor = 0, timer = null, started = false;

function paint(position) {
  const state = DATA.states[position - 1];
  const cell = cells[position - 1];
  cells.forEach(other => other.classList.remove("now"));
  cell.classList.add("now");
  if (state === DATA.warmup) { cell.classList.add("warm"); } else { cell.style.background = DATA.colors[state]; }
  const attack = state === DATA.attack;
  badge.textContent = attack ? DATA.attack : DATA.normal;
  badge.classList.toggle("alert", attack);
  count.textContent = position;
  if (attack) {
    let start = position;
    while (start > 1 && DATA.states[start - 2] === DATA.attack) start -= 1;
    const streak = position - start + 1;
    detail.textContent = "#" + DATA.orders[start - 1] + "부터 " + streak + "건째 · 지속 " + streak + "초 (재생 1건 = 1초)";
  } else if (state === DATA.warmup) {
    detail.textContent = "최근 Flow " + position + "건 · 10건이 모이면 구간을 판단";
  } else {
    detail.textContent = "최근 10건 중 공격 의심 50% 미만";
  }
}
function finish() {
  clearInterval(timer); timer = null;
  play.textContent = "다시 재생";
  cells.forEach(other => other.classList.remove("now"));
  done.innerHTML = DATA.summary;
}
function tick() {
  cursor += 1;
  paint(cursor);
  if (cursor >= DATA.states.length) finish();
}
function start() {
  if (cursor >= DATA.states.length) reset();
  started = true;
  play.textContent = "일시정지";
  timer = setInterval(tick, STEP_MS);
}
function pause() { clearInterval(timer); timer = null; play.textContent = "재생"; }
function reset() {
  pause();
  cursor = 0;
  cells.forEach(cell => { cell.className = ""; cell.style.background = ""; });
  badge.textContent = "재생 준비"; badge.classList.remove("alert");
  count.textContent = "0"; detail.textContent = "최근 10건 기준 구간 상태"; done.textContent = "";
}
play.addEventListener("click", () => (timer ? pause() : start()));
document.getElementById("reset").addEventListener("click", reset);
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
if ("IntersectionObserver" in window && !reduced) {
  new IntersectionObserver((entries, observer) => {
    if (entries.some(entry => entry.isIntersecting) && !started) { start(); observer.disconnect(); }
  }, { threshold: 0.6 }).observe(strip);
}
</script></body></html>"""


def demo_player_html(summary: dict) -> str:
    """Return a standalone document that replays the recorded window states."""
    states = state_timeline(summary)
    orders = {change["position"]: change["replay_order"] for change in summary["transitions"]}
    first_order = summary["transitions"][0]["replay_order"]
    replay_orders = [first_order + index for index in range(len(states))]
    for position, order in orders.items():
        replay_orders[position - 1] = order
    ticks = [[change["position"], f"#{change['replay_order']} {change['state']}"] for change in summary["transitions"]]
    if ticks[0][0] == 1:
        ticks[0][1] = f"#{replay_orders[0]}"
    if summary["total"] not in {position for position, _ in ticks}:
        ticks.append([summary["total"], f"#{replay_orders[-1]}"])
    finished = (
        f"재생 완료 · 공격 의심 <b>{summary['suspect_count']:,}건</b> · "
        f"유형 일치 <b>{summary['type_match']:,} / {summary['labelled']:,}</b> · {escape(transition_text(summary))}"
    )
    data = {
        "states": states,
        "orders": replay_orders,
        "ticks": ticks,
        "colors": PLAYER_STATE_COLORS,
        "warmup": WARMUP_STATE,
        "normal": NORMAL_STATE,
        "attack": ATTACK_STATE,
        "summary": finished,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (
        _PLAYER_TEMPLATE.replace("__DATA__", payload)
        .replace("__TOTAL__", str(summary["total"]))
        .replace("__NORMAL__", PLAYER_STATE_COLORS[NORMAL_STATE])
        .replace("__ATTACK__", PLAYER_STATE_COLORS[ATTACK_STATE])
    )
