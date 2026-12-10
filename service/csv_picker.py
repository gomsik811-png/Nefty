"""Read a small CSV through the existing Streamlit session."""

from io import BytesIO
from pathlib import Path

import streamlit as st


MAX_CSV_MB = 5
MAX_CSV_BYTES = MAX_CSV_MB * 1024 * 1024

_picker = st.components.v2.component(
    "nefty_session_csv",
    html="""
        <input type="file" accept=".csv,text/csv" hidden>
        <button type="button">CSV 파일 선택</button>
        <p role="status" aria-live="polite"></p>
    """,
    css="""
        button {
            width: 100%;
            min-height: 2.5rem;
            padding: 0.35rem 0.75rem;
            border: 1px solid var(--st-border-color, #27384b);
            border-radius: 0.5rem;
            background: var(--st-secondary-background-color, #172333);
            color: var(--st-text-color, #ecf3fb);
            font: inherit;
            cursor: pointer;
        }
        button:hover { border-color: var(--st-primary-color, #22d3ee); }
        button:focus-visible { outline: 2px solid var(--st-primary-color, #22d3ee); outline-offset: 2px; }
        p:empty { display: none; }
        p { margin: 0.45rem 0 0; font-size: 0.85em; }
    """,
    js="""
        export default function ({ parentElement, setTriggerValue, data }) {
            const input = parentElement.querySelector("input");
            const button = parentElement.querySelector("button");
            const status = parentElement.querySelector("p");

            button.onclick = () => input.click();
            input.onchange = async () => {
                const file = input.files[0];
                input.value = "";
                if (!file) return;
                if (!file.name.toLowerCase().endsWith(".csv")) {
                    status.textContent = "지원 형식 · .csv";
                    return;
                }
                if (file.size > data.maxBytes) {
                    status.textContent = `파일 크기 초과 · 최대 ${data.maxMb}MB`;
                    return;
                }
                button.disabled = true;
                try {
                    const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
                    setTriggerValue("csv", { name: file.name, text });
                    status.textContent = "CSV 검증 중";
                } catch {
                    status.textContent = "파일 읽기 실패 · UTF-8 CSV 확인";
                } finally {
                    button.disabled = false;
                }
            };
        }
    """,
)


def select_session_csv():
    result = _picker(
        key="nefty_session_csv",
        data={"maxBytes": MAX_CSV_BYTES, "maxMb": MAX_CSV_MB},
        on_csv_change=lambda: None,
    )
    return result.get("csv")


def session_csv_source(selection):
    if not isinstance(selection, dict):
        raise ValueError("CSV 선택 정보 형식 오류")
    name = selection.get("name")
    content = selection.get("text")
    if not isinstance(name, str) or not isinstance(content, str):
        raise ValueError("CSV 파일 이름 또는 본문 누락")
    name = Path(name).name
    if not name.casefold().endswith(".csv"):
        raise ValueError("지원 형식: .csv")
    payload = content.encode("utf-8")
    if len(payload) > MAX_CSV_BYTES:
        raise ValueError(f"파일 크기 초과 · 최대 {MAX_CSV_MB}MB")
    return BytesIO(payload), name
