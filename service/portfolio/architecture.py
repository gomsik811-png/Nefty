"""Interactive HTML version of the team's draw.io system diagram.

The boxes, labels and arrows come from the team diagram (draw.io, 네프티파이 구성도).
Solid arrows are the implemented demo path; dashed arrows are operating-environment
design assumptions. A spark of "current" starts at the shop service and ① and runs
through every stage to the operator, then the loop starts again.

``st.html`` strips SVG, so the page embeds this document with ``st.iframe``.
The module uses only the standard library.
"""

import json
from dataclasses import dataclass
from html import escape

WIDTH, HEIGHT = 1200, 640
DIAGRAM_HEIGHT = 560  # iframe height in px: about the SVG height at the page width of ~1,000px.

# Colours mirror the --pf-* tokens in portfolio.css (the iframe cannot read them).
TOKENS = {
    "bg": "#0f1926", "panel": "#131e2c", "panel2": "#172333", "line": "#27384b",
    "text": "#ecf3fb", "sub": "#afbed0", "muted": "#8597ab",
    "acc": "#22d3ee", "acc2": "#4de3f5", "ok": "#34c38f", "warn": "#f0ad5a",
}


@dataclass(frozen=True)
class Node:
    id: str
    x: float
    y: float
    w: float
    h: float
    title: str
    lines: tuple[str, ...] = ()
    shape: str = "box"  # box | cylinder | document | note
    design: bool = False  # dashed outline: design assumption, not implemented

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def right(self):
        return self.x + self.w

    @property
    def bottom(self):
        return self.y + self.h


@dataclass(frozen=True)
class Group:
    x: float
    y: float
    w: float
    h: float
    label: str
    design: bool = False


@dataclass(frozen=True)
class Edge:
    id: str
    points: tuple[tuple[float, float], ...]
    label: str
    label_at: tuple[float, float]
    target: str
    design: bool = False


N = {node.id: node for node in (
    # operating-environment pipeline (design assumption)
    Node("shop", 20, 56, 128, 84, "쇼핑몰 서비스", ("웹서버·네트워크 장비", "트래픽 발생"), design=True),
    Node("pdb", 196, 48, 140, 100, "① 트래픽·패킷 DB", ("쇼핑몰 운영 DB", "원시 이벤트 시간순 적재"), "cylinder", True),
    Node("ext", 384, 56, 140, 84, "② 1차 전처리", ("패킷 → 양방향 Flow", "특성 69개 · 수 초 배치"), design=True),
    Node("ftab", 572, 48, 136, 100, "Flow 특성 테이블", ("학습 데이터와 같은 열", "69개 + 순번·시각"), "cylinder", True),
    # implemented demo path
    Node("csv", 20, 258, 124, 94, "Flow CSV", ("현재 시연 입력", "검증 샘플 100건", "1초에 1건 재생"), "document"),
    Node("p3", 192, 258, 138, 94, "③ 2차 전처리", ("입력 검증 7단계 → 거부", "메타 분리", "모델 입력 69열 변환")),
    Node("p4", 372, 258, 132, 94, "④ 모델 추론", ("5개 클래스 확률", "예측 유형", "공격 점수 = 1 − 정상")),
    Node("p5", 546, 258, 120, 94, "⑤ 위험 판정", ("공격 의심 ≥ 70%", "주의 ≥ 40%", "기준 조정 가능")),
    Node("hist", 690, 224, 128, 78, "분석 이력", ("세션 메모리", "CSV 다운로드"), "document"),
    Node("win", 690, 326, 128, 88, "구간 상태 판단", ("최근 N건 집계", "→ 공격 진행 중", "유형·지속·위험도")),
    Node("dash", 862, 218, 172, 200, "⑥ 대시보드", (
        "상태 배너", "재생 패널 · 요약 지표", "공격 흐름 그래프 3종", "Flow 상세",
        "분석 기록 · 판정 변경", "성능 패널", "기준 조정 슬라이더",
    )),
    # offline training path
    Node("raw", 20, 490, 140, 60, "원본 데이터셋", ("UIA-IOT-IDS Original", "5개 클래스 라벨")),
    Node("code", 20, 558, 140, 60, "공용 코드 저장소", ("dataset.py · results.py", "학습·서비스 같은 전처리")),
    Node("train", 212, 500, 150, 106, "학습·평가·선정", ("split_v2 그룹 층화 분할", "모델 학습·평가", "관문 → Macro F1 → FPR")),
    Node("bundle", 410, 494, 140, 120, "모델 묶음 저장소", ("runs/ 실행별 폴더", "모델 · 전처리 명세", "· 실행 정보"), "cylinder"),
    Node("rdb", 690, 494, 140, 106, "결과 DB", ("예측·상태·성능 기록", "(설계 가정)"), "cylinder", True),
    # notes
    Node("note_rule", 884, 464, 304, 76, "핵심 조건", (
        "② 1차 전처리가 UIA-IOT-IDS의",
        "Flow 추출 방식과 같아야 모델을 그대로",
        "쓴다. 다르면 같은 규칙으로 재학습한다.",
    ), "note"),
    Node("note_gap", 884, 548, 304, 76, "한계 · 도메인 차이", (
        "IoT 장비 트래픽으로 학습해 쇼핑몰",
        "웹 트래픽에서는 오탐이 늘 수 있다.",
        "운영 데이터로 재평가·재학습이 필요하다.",
    ), "note"),
)}

OPERATOR = (1112, 318)  # head centre of the operator figure

GROUPS = (
    Group(10, 18, 712, 148, "운영 환경 · 설계 가정 (점선)", design=True),
    Group(176, 202, 656, 228, "추론 모듈 · service/ · 단일 프로세스"),
    Group(846, 202, 342, 228, "웹앱 · Streamlit"),
    Group(10, 462, 556, 164, "오프라인 학습 경로 · Colab · Drive"),
)


def _r(node: str):
    return (N[node].right, N[node].cy)


def _l(node: str):
    return (N[node].x, N[node].cy)


def _gap(a: str, b: str, y: float | None = None):
    """Label position in the middle of the gap between two side-by-side nodes."""
    return ((N[a].right + N[b].x) / 2, N[a].cy if y is None else y)


EDGES = (
    # design assumption chain
    Edge("e_shop", (_r("shop"), _l("pdb")), "패킷 로그", _gap("shop", "pdb"), "pdb", True),
    Edge("e_pdb", (_r("pdb"), _l("ext")), "구간 조회", _gap("pdb", "ext"), "ext", True),
    Edge("e_ext", (_r("ext"), _l("ftab")), "Flow 단위", _gap("ext", "ftab"), "ftab", True),
    Edge("e_ftab", ((N["ftab"].cx, N["ftab"].bottom), (N["ftab"].cx, 178), (N["p3"].cx, 178), (N["p3"].cx, N["p3"].y)),
         "주기 조회", (420, 178), "p3", True),
    # implemented path (current flows here)
    Edge("e_csv", (_r("csv"), _l("p3")), "재생 입력", _gap("csv", "p3"), "p3"),
    Edge("e_p3", (_r("p3"), _l("p4")), "69열", _gap("p3", "p4"), "p4"),
    Edge("e_p4", (_r("p4"), _l("p5")), "확률", _gap("p4", "p5"), "p5"),
    Edge("e_p5_hist", ((N["p5"].right, 270), (N["hist"].x, 270)), "예측 + 판정", (636, 238), "hist"),
    Edge("e_p5_dash", ((N["p5"].x + 26, N["p5"].y), (N["p5"].x + 26, 192), (1004, 192), (1004, N["dash"].y)),
         "등급", (780, 192), "dash"),
    Edge("e_hist_dash", (_r("hist"), (N["dash"].x, N["hist"].cy)), "이력", _gap("hist", "dash", N["hist"].cy), "dash"),
    Edge("e_dash_op", (_r("dash"), (OPERATOR[0] - 26, N["dash"].cy)), "", (0, 0), "op"),
    Edge("e_model", ((N["bundle"].cx, N["bundle"].y), (N["bundle"].cx, 446), (N["p4"].cx, 446), (N["p4"].cx, N["p4"].bottom)),
         "모델 파일 3개 · 로드 시 검증", (459, 446), "p4"),
    Edge("e_raw", (_r("raw"), (N["train"].x, N["raw"].cy)), "통합 CSV", _gap("raw", "train"), "train"),
    Edge("e_code", (_r("code"), (N["train"].x, N["code"].cy)), "공용 코드", _gap("code", "train", N["code"].cy), "train"),
    Edge("e_train", (_r("train"), _l("bundle")), "결과 저장", _gap("train", "bundle", N["train"].cy), "bundle"),
    # design assumption around the service
    Edge("e_hist_win", ((N["hist"].cx, N["hist"].bottom), (N["win"].cx, N["win"].y)), "최근 N건", (N["hist"].cx, 314), "win", True),
    Edge("e_win_dash", (_r("win"), (N["dash"].x, N["win"].cy)), "상태", _gap("win", "dash", N["win"].cy), "dash", True),
    Edge("e_hist_rdb", ((N["hist"].x, 292), (678, 292), (678, N["rdb"].cy), _l("rdb")), "기록", (678, 452), "rdb", True),
    Edge("e_rdb_dash", (_r("rdb"), (872, N["rdb"].cy), (872, N["dash"].bottom)), "조회", (851, N["rdb"].cy), "dash", True),
)

# Where each edge starts, so the start node lights up when the current leaves it.
SOURCES = {
    "e_shop": "shop", "e_pdb": "pdb", "e_ext": "ext", "e_ftab": "ftab", "e_csv": "csv",
    "e_p3": "p3", "e_p4": "p4", "e_p5_hist": "p5", "e_p5_dash": "p5", "e_hist_dash": "hist",
    "e_hist_win": "hist", "e_win_dash": "win", "e_dash_op": "dash", "e_model": "bundle",
}

# Animation timeline: each step lights its edges together, then the next step starts.
# It starts at the shop and ① like the full operating flow; the dashed (not yet
# implemented) stages are part of the run, and the Flow CSV joins at ③ as their stand-in.
TIMELINE = (
    (("e_shop",), 650),
    (("e_pdb",), 600),
    (("e_ext",), 600),
    (("e_ftab", "e_csv"), 900),
    (("e_p3", "e_model"), 650),
    (("e_p4",), 520),
    (("e_p5_hist", "e_p5_dash"), 900),
    (("e_hist_dash", "e_hist_win"), 520),
    (("e_win_dash",), 450),
    (("e_dash_op",), 600),
)


def _path(points) -> str:
    head, *rest = points
    return f"M{head[0]:g},{head[1]:g} " + " ".join(f"L{x:g},{y:g}" for x, y in rest)


def _text_lines(node: Node) -> str:
    if node.shape == "note":
        title_y = node.y + 20
        out = [f'<text class="t-note-title" x="{node.x + 14:g}" y="{title_y:g}">{escape(node.title)}</text>']
        out += [
            f'<text class="t-note" x="{node.x + 14:g}" y="{title_y + 17 + i * 15:g}">{escape(line)}</text>'
            for i, line in enumerate(node.lines)
        ]
        return "".join(out)
    if node.id == "dash":
        out = [f'<text class="t-title" x="{node.x + 16:g}" y="{node.y + 28:g}">{escape(node.title)}</text>']
        out += [
            f'<text class="t-item" x="{node.x + 16:g}" y="{node.y + 56 + i * 20:g}">· {escape(line)}</text>'
            for i, line in enumerate(node.lines)
        ]
        return "".join(out)
    top = node.y + (18 if node.shape == "cylinder" else 0)
    body = node.h - (22 if node.shape == "cylinder" else 0) - (8 if node.shape == "document" else 0)
    block = 18 + 15 * len(node.lines)
    start = top + (body - block) / 2 + 13
    out = [f'<text class="t-title" x="{node.cx:g}" y="{start:g}" text-anchor="middle">{escape(node.title)}</text>']
    out += [
        f'<text class="t-sub" x="{node.cx:g}" y="{start + 18 + i * 15:g}" text-anchor="middle">{escape(line)}</text>'
        for i, line in enumerate(node.lines)
    ]
    return "".join(out)


def _shape(node: Node) -> str:
    cls = "node" + (" design" if node.design else "") + (" note" if node.shape == "note" else "")
    x, y, w, h = node.x, node.y, node.w, node.h
    if node.shape == "cylinder":
        ry = 10
        body = (
            f'<path class="shape" d="M{x:g},{y + ry:g} L{x:g},{y + h - ry:g} '
            f'A{w / 2:g},{ry} 0 0 0 {x + w:g},{y + h - ry:g} L{x + w:g},{y + ry:g} '
            f'A{w / 2:g},{ry} 0 0 0 {x:g},{y + ry:g} Z"/>'
            f'<path class="rim" d="M{x:g},{y + ry:g} A{w / 2:g},{ry} 0 0 0 {x + w:g},{y + ry:g}"/>'
        )
    elif node.shape == "document":
        wave = 8
        body = (
            f'<path class="shape" d="M{x + 10:g},{y:g} H{x + w - 10:g} Q{x + w:g},{y:g} {x + w:g},{y + 10:g} '
            f'V{y + h - wave:g} Q{x + w * 0.75:g},{y + h - wave * 2:g} {x + w / 2:g},{y + h - wave:g} '
            f'T{x:g},{y + h - wave:g} V{y + 10:g} Q{x:g},{y:g} {x + 10:g},{y:g} Z"/>'
        )
    else:
        body = f'<rect class="shape" x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="12"/>'
    return f'<g class="{cls}" id="n-{node.id}">{body}{_text_lines(node)}</g>'


def _group(group: Group) -> str:
    cls = "group" + (" design" if group.design else "")
    return (
        f'<g class="{cls}"><rect x="{group.x:g}" y="{group.y:g}" width="{group.w:g}" height="{group.h:g}" rx="16"/>'
        f'<text class="t-group" x="{group.x + 14:g}" y="{group.y + 17:g}">{escape(group.label)}</text></g>'
    )


def _edge(edge: Edge) -> str:
    cls = "edge" + (" design" if edge.design else " live")
    d = _path(edge.points)
    return (
        f'<g class="{cls}" id="{edge.id}" data-target="{edge.target}" data-source="{SOURCES.get(edge.id, "")}">'
        f'<path class="wire" d="{d}" marker-end="url(#{"arrow-d" if edge.design else "arrow"})"/>'
        f'<path class="flow" d="{d}"/></g>'
    )


def _label_width(label: str) -> float:
    """Rough width at 10px: Hangul is about one em, Latin and digits about 0.6 em."""
    return 10 + sum(10 if ord(char) > 0x3000 else 3 if char == " " else 6 for char in label)


def _edge_label(edge: Edge) -> str:
    if not edge.label:
        return ""
    width = _label_width(edge.label)
    lx, ly = edge.label_at
    return (
        f'<g class="elabel" data-edge="{edge.id}"><rect x="{lx - width / 2:g}" y="{ly - 8:g}" width="{width:g}" height="16" rx="8"/>'
        f'<text x="{lx:g}" y="{ly + 3.5:g}" text-anchor="middle">{escape(edge.label)}</text></g>'
    )


def _operator() -> str:
    x, y = OPERATOR
    return (
        '<g class="node op" id="n-op">'
        f'<circle class="halo" cx="{x}" cy="{y + 22}" r="46"/>'
        f'<circle class="shape" cx="{x}" cy="{y}" r="13"/>'
        f'<path class="body" d="M{x},{y + 13} V{y + 52} M{x - 22},{y + 28} H{x + 22} '
        f'M{x},{y + 52} L{x - 16},{y + 80} M{x},{y + 52} L{x + 16},{y + 80}"/>'
        f'<text class="t-title" x="{x}" y="{y + 104}" text-anchor="middle">운영자</text>'
        f'<text class="t-sub" x="{x}" y="{y + 121}" text-anchor="middle">재생·기준 조작</text>'
        f'<text class="t-sub" x="{x}" y="{y + 136}" text-anchor="middle">위험 판단</text></g>'
    )


def _legend() -> str:
    y = HEIGHT - 6
    return (
        f'<g class="legend"><path class="wire live-l" d="M760,{y - 4} H792"/>'
        f'<text x="800" y="{y}">실선 · 구현 범위 (이번 시연)</text>'
        f'<path class="wire design-l" d="M960,{y - 4} H992"/>'
        f'<text x="1000" y="{y}">점선 · 설계 가정 (운영 환경)</text></g>'
    )


CSS = """
:root { color-scheme: dark; }
html, body { margin: 0; background: %(bg)s; }
body { font-family: "Pretendard", "Noto Sans KR", "Malgun Gothic", "Apple SD Gothic Neo", sans-serif; }
svg { display: block; width: 100%%; height: auto; max-height: calc(100vh - 4px); margin: 0 auto; }
.group rect { fill: #111b29; stroke: #1f4a5a; stroke-width: 1.2; }
.group.design rect { fill: none; stroke: %(line)s; stroke-dasharray: 6 6; }
.t-group { fill: %(muted)s; font-size: 11px; font-weight: 700; letter-spacing: .02em; }
.node .shape { fill: %(panel2)s; stroke: %(line)s; stroke-width: 1.4; transition: stroke .35s, fill .35s, filter .35s; }
.node .rim { fill: none; stroke: %(line)s; stroke-width: 1.4; }
.node.design .shape, .node.design .rim { fill: %(panel)s; stroke-dasharray: 5 5; }
.node.note .shape { fill: #141d2a; stroke: #3a3322; }
.t-title { fill: %(text)s; font-size: 13.5px; font-weight: 700; }
.node.design .t-title { fill: %(sub)s; }
.t-sub { fill: %(muted)s; font-size: 10.6px; }
.t-item { fill: %(sub)s; font-size: 11.4px; }
.t-note-title { fill: %(warn)s; font-size: 11.5px; font-weight: 700; }
.t-note { fill: %(muted)s; font-size: 10.4px; }
.edge .wire { fill: none; stroke: #3c5772; stroke-width: 1.6; transition: stroke .3s; }
.edge.design .wire { stroke: #33465b; stroke-dasharray: 5 5; }
.edge .flow { fill: none; stroke: none; }
.edge.on .wire { stroke: %(acc)s; }
.edge.design.on .wire { stroke: #2aa7bd; }
.edge.on .flow { stroke: %(acc2)s; stroke-width: 2.6; stroke-dasharray: 2 14; animation: run .55s linear infinite; filter: url(#glow); }
.elabel rect { fill: %(bg)s; stroke: #22344a; }
.elabel text { fill: %(muted)s; font-size: 10px; }
.elabel.on rect { stroke: #1f6b7d; }
.elabel.on text { fill: %(acc2)s; }
.node.lit .shape, .node.lit .rim { stroke: %(acc)s; fill: #12303d; filter: url(#glow-soft); }
.node.lit .t-title { fill: #ffffff; }
.op .body { fill: none; stroke: %(sub)s; stroke-width: 3; stroke-linecap: round; transition: stroke .35s; }
.op .shape { fill: %(panel2)s; stroke: %(sub)s; stroke-width: 3; }
.op .halo { fill: %(acc)s; opacity: 0; }
.op.lit .body, .op.lit .shape { stroke: %(acc2)s; filter: url(#glow-soft); }
.op.lit .halo { animation: halo 1.4s ease-out; }
.spark { fill: #e9fdff; filter: url(#glow); }
.legend text { fill: %(muted)s; font-size: 11px; }
.legend .live-l { stroke: %(acc)s; stroke-width: 2; }
.legend .design-l { stroke: #4a6078; stroke-width: 2; stroke-dasharray: 5 5; }
@keyframes run { to { stroke-dashoffset: -16; } }
@keyframes halo { 0%% { opacity: .35; r: 20px; } 100%% { opacity: 0; r: 70px; } }
@media (prefers-reduced-motion: reduce) {
  .edge.on .flow, .op.lit .halo { animation: none; }
}
""" % TOKENS

SCRIPT = """
(() => {
  const timeline = %(timeline)s;
  const svg = document.querySelector('svg');
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const edge = id => document.getElementById(id);
  const node = id => document.getElementById('n-' + id);
  const lightAll = () => timeline.forEach(([ids]) => ids.forEach(id => {
    edge(id).classList.add('on'); node(edge(id).dataset.target).classList.add('lit');
    const tag = document.querySelector(`.elabel[data-edge="${id}"]`); if (tag) tag.classList.add('on');
  }));
  if (still) { lightAll(); timeline.forEach(([ids]) => ids.forEach(id => { const s = edge(id).dataset.source; if (s) node(s).classList.add('lit'); })); return; }
  const reset = () => document.querySelectorAll('.on, .lit').forEach(el => el.classList.remove('on', 'lit'));
  const travel = (id, ms) => new Promise(done => {
    const g = edge(id), path = g.querySelector('.wire'), length = path.getTotalLength();
    const spark = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    spark.setAttribute('r', 4.5); spark.setAttribute('class', 'spark'); svg.appendChild(spark);
    g.classList.add('on');
    if (g.dataset.source) node(g.dataset.source).classList.add('lit');
    const tag = document.querySelector(`.elabel[data-edge="${id}"]`); if (tag) tag.classList.add('on');
    const t0 = performance.now();
    const step = now => {
      const k = Math.min(1, (now - t0) / ms), p = path.getPointAtLength(length * k);
      spark.setAttribute('cx', p.x); spark.setAttribute('cy', p.y);
      if (k < 1) requestAnimationFrame(step);
      else { spark.remove(); node(g.dataset.target).classList.add('lit'); done(); }
    };
    requestAnimationFrame(step);
  });
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const run = async () => {
    for (;;) {
      reset();
      for (const [ids, ms] of timeline) {
        await Promise.all(ids.map(id => travel(id, ms)));
      }
      await wait(2600);
    }
  };
  run();
})();
"""


def architecture_html() -> str:
    """Return a standalone HTML document with the animated system diagram."""
    timeline = json.dumps([[list(ids), ms] for ids, ms in TIMELINE])
    defs = (
        '<defs>'
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="#5b7a99"/></marker>'
        '<marker id="arrow-d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#3f556c"/></marker>'
        '<filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2.6" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
        '<filter id="glow-soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="3.5" result="b"/>'
        '<feColorMatrix in="b" type="matrix" values="0 0 0 0 0.13  0 0 0 0 0.83  0 0 0 0 0.93  0 0 0 .55 0"/>'
        '<feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
        '</defs>'
    )
    body = (
        "".join(_group(group) for group in GROUPS)
        + "".join(_edge(edge) for edge in EDGES)
        + "".join(_shape(node) for node in N.values())
        + _operator()
        + "".join(_edge_label(edge) for edge in EDGES)
        + _legend()
    )
    summary = (
        "네프티파이 시스템 구성도. Flow CSV가 ③ 2차 전처리, ④ 모델 추론, ⑤ 위험 판정을 거쳐 "
        "분석 이력과 함께 ⑥ 대시보드에 표시되고 운영자가 위험을 판단한다. 모델 파일은 오프라인 학습 경로의 "
        "모델 묶음 저장소에서 ④로 로드된다. 트래픽·패킷 DB, 1차 전처리, Flow 특성 테이블, 결과 DB는 설계 가정이다."
    )
    return (
        '<!doctype html><html lang="ko"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>네프티파이 시스템 구성도</title><style>{CSS}</style></head><body>'
        f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="t d">'
        f'<title id="t">네프티파이 시스템 구성도</title><desc id="d">{escape(summary)}</desc>'
        f'{defs}{body}</svg><script>{SCRIPT % {"timeline": timeline}}</script></body></html>'
    )
