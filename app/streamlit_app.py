"""Mood & Alert Pulse — Real-Time Emotion Stream Monitor (Module 5).

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys
import time

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_PROCESSED_DIR, LABEL_ID_TO_NAME, PIPELINE_PATH  # noqa: E402
from src.m5_live import predict, top_terms  # noqa: E402

st.set_page_config(page_title="Mood & Alert Pulse", layout="wide")

COLORS = {
    "joy": "#0f766e",
    "sadness": "#3b6ea5",
    "anger": "#c2413b",
    "love": "#a3477c",
    "fear": "#5b5ea6",
    "surprise": "#b46d1f",
}
BLUESKY_DEMO_PATH = ROOT_DIR / "data" / "bluesky_demo_stream.csv"
HAIRLINE_PATH = ROOT_DIR / "hairline-mood-dial.html"

st.html((Path(__file__).with_name("pulse.html")).read_text(encoding="utf-8"))


def render_hairline_widget() -> None:
    """Embed the validated interactive Hairline mood-dial figure."""
    if not HAIRLINE_PATH.exists():
        return
    html_src = HAIRLINE_PATH.read_text(encoding="utf-8")
    # Strip standalone bench controls cleanly when embedded in the dashboard header
    compact_css = (
        "<style>"
        "html,body{margin:0;padding:0;background:#f7f8fa!important;overflow:hidden;}"
        ".controls,#means,#rules,#name{display:none!important;}"
        "main{padding:0!important;margin:0!important;min-height:0!important;max-width:none!important;}"
        ".plate{background:#f7f8fa!important;border:none!important;box-shadow:none!important;padding:0!important;margin:0!important;position:relative;}"
        "#stage{width:100%!important;height:216px!important;display:flex;align-items:center;justify-content:center;}"
        "#stage svg{width:100%!important;height:216px!important;max-width:290px!important;display:block;}"
        "#read{position:absolute;right:6px;bottom:4px;font-size:11px;opacity:0.55;}"
        "</style>"
    )
    injected = html_src.replace("</head>", compact_css + "</head>", 1)
    components.html(injected, height=220, scrolling=False)


def render_metrics(items: list[tuple[str, str]]) -> None:
    cards = []
    for idx, (label, value) in enumerate(items):
        cls = "mp-metric is-primary" if idx == 0 else "mp-metric"
        cards.append(f'<div class="{cls}"><small>{escape(label)}</small><strong>{escape(value)}</strong></div>')
    st.html(f'<div class="mp-metrics">{"".join(cards)}</div>')


def render_probabilities(scores: dict[str, float]) -> None:
    rows = []
    for label, score in sorted(scores.items(), key=lambda pair: -pair[1]):
        rows.append(
            f'<div class="mp-row">'
            f'<span>{escape(label.title())}</span>'
            f'<div class="mp-track"><i class="mp-fill" style="width:{score:.2%};background:{COLORS[label]}"></i></div>'
            f'<b>{score:.1%}</b>'
            f'</div>'
        )
    st.html(f'<div class="mp-bars">{"".join(rows)}</div>')


def render_history_chart(history: list[dict[str, int]]) -> None:
    frame = pd.DataFrame(history).rename(columns=str.title)
    frame["Event"] = range(1, len(frame) + 1)
    long_df = frame.melt("Event", var_name="Emotion", value_name="Count")

    domain = [k.title() for k in COLORS]
    palette = list(COLORS.values())
    color_enc = alt.Color(
        "Emotion:N",
        scale=alt.Scale(domain=domain, range=palette),
        legend=alt.Legend(
            orient="top-left",
            direction="horizontal",
            title=None,
            symbolType="circle",
            symbolSize=70,
            labelFont="Instrument Sans, sans-serif",
            labelFontSize=12,
            labelColor="#334155",
            columnPadding=16,
            offset=8,
        ),
    )
    x_enc = alt.X(
        "Event:Q",
        title="Stream event",
        scale=alt.Scale(domain=[1, max(2, len(frame))], nice=False),
        axis=alt.Axis(tickMinStep=1, tickCount=8, grid=False, domainColor="#e2e8f0", tickColor="#e2e8f0"),
    )
    y_max = max(3, int(long_df["Count"].max()) + 1)
    y_enc = alt.Y(
        "Count:Q",
        title="Window count",
        scale=alt.Scale(domain=[0, y_max], nice=False),
        axis=alt.Axis(tickMinStep=1, grid=True, gridDash=[3, 3], gridColor="#e2e8f0", domain=False, tickSize=0),
    )

    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["Event"], empty=False)

    area = (
        alt.Chart(long_df)
        .mark_area(interpolate="monotone", opacity=0.07)
        .encode(x=x_enc, y=y_enc, color=color_enc)
    )
    lines = (
        alt.Chart(long_df)
        .mark_line(interpolate="monotone", strokeWidth=2.4)
        .encode(x=x_enc, y=y_enc, color=color_enc)
    )
    points = (
        lines.mark_circle(size=55, stroke="#ffffff", strokeWidth=1.5)
        .encode(opacity=alt.condition(nearest, alt.value(1), alt.value(0)))
    )
    selectors = (
        alt.Chart(frame)
        .mark_rule(color="#cbd5e1", strokeWidth=1.2, strokeDash=[3, 3])
        .encode(
            x="Event:Q",
            opacity=alt.condition(nearest, alt.value(0.9), alt.value(0)),
            tooltip=[alt.Tooltip("Event:Q", title="Event")]
            + [alt.Tooltip(f"{col}:Q", title=col) for col in domain],
        )
        .add_params(nearest)
    )

    chart = (
        alt.layer(area, lines, points, selectors)
        .properties(height=310, padding={"top": 8, "right": 12, "bottom": 4, "left": 4})
        .configure_view(strokeWidth=0, fill="#ffffff")
        .configure_axis(
            labelFont="JetBrains Mono, monospace",
            labelFontSize=11,
            labelColor="#64748b",
            titleFont="Instrument Sans, sans-serif",
            titleFontSize=12,
            titleColor="#475569",
            titlePadding=10,
        )
    )
    st.altair_chart(chart, width="stretch")


@st.cache_resource
def load_model(modified_ns: int):
    return joblib.load(PIPELINE_PATH)


def render_stream_mode(data: pd.DataFrame, source_tag: str, text_col: str, ts_col: str | None = None) -> None:
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1, 1.2, 1, 1.4, 1], vertical_alignment="center")
        window_size = c3.selectbox("Window", [10, 20], key=f"win_{source_tag}")
        default_count = min(30, len(data))
        count = c1.number_input("Events", min_value=min(window_size, len(data)), max_value=len(data), value=default_count, key=f"cnt_{source_tag}")
        pace = c2.slider("Interval (s)", 0.1, 1.0, 0.1, 0.1, key=f"pace_{source_tag}")
        threshold = c4.slider("Alert limit (%)", 0, 100, 20, key=f"thr_{source_tag}")
        start_clicked = c5.button("Start", type="primary", width="stretch", key=f"go_{source_tag}")

    if not start_clicked:
        return

    panel = st.empty()
    history: list[dict[str, int]] = []
    labels: list[str] = []
    t_start = time.perf_counter()

    for idx, row in enumerate(data.iloc[: int(count)].itertuples(index=False), start=1):
        text = str(getattr(row, text_col))
        r = predict(pipe, text, source_tag)
        labels.append(r["predicted_label"])
        window = labels[-window_size:]
        counts = {k: window.count(k) for k in LABEL_ID_TO_NAME.values()}
        history.append(counts)
        share = (counts["anger"] + counts["fear"]) / len(window)
        elapsed = time.perf_counter() - t_start
        rate = f"{(idx - 1) / elapsed:.1f} / s" if idx > 1 and elapsed > 0 else "0.0 / s"
        ts_meta = f" · {getattr(row, ts_col)}" if ts_col and hasattr(row, ts_col) else ""

        with panel.container():
            render_metrics([
                ("Latest", labels[-1].title()),
                ("Events", f"{idx} / {int(count)}"),
                ("Latency", f"{r['total_ms']:.2f} ms"),
                ("Throughput", rate),
            ])
            st.html(
                f'<div class="mp-feed-card">'
                f'<div class="mp-feed-meta"><span>#{idx}{escape(ts_meta)}</span>'
                f'<span>{r["confidence"]:.1%} confidence</span></div>'
                f'{escape(text)}</div>'
            )
            if len(window) >= window_size and share * 100 > threshold:
                st.error(f"Spike alert: anger + fear reached {share:.0%} over the last {window_size} events.")
            elif len(window) >= window_size:
                st.success(f"Normal range: anger + fear at {share:.0%} over the last {window_size} events.")
            with st.container(border=True):
                st.subheader("Rolling emotion trend")
                render_history_chart(history)

        if idx < int(count):
            time.sleep(pace)


# --- Header ---
h_left, h_right = st.columns([1.8, 1.2], vertical_alignment="center")
with h_left:
    st.html(
        '<div class="mp-title">'
        '<h1>Mood &amp; Alert Pulse</h1>'
        '<p>Real-time six-class emotion scoring, rolling window trends, and anger/fear spike alerts.</p>'
        '</div>'
    )
with h_right:
    render_hairline_widget()

st.html('<hr class="mp-divider">')

if not PIPELINE_PATH.exists():
    st.error("Trained pipeline not found. Run `python src/m3_train.py` and refresh.")
    st.stop()

pipe = load_model(PIPELINE_PATH.stat().st_mtime_ns)

mode = st.segmented_control(
    "Mode",
    ["Single", "Test Stream", "Live Social Feed"],
    default="Single",
    required=True,
    width="stretch",
    label_visibility="collapsed",
)

if mode == "Single":
    with st.form("single_form"):
        entry, action = st.columns([5.2, 1], vertical_alignment="bottom")
        text = entry.text_input(
            "Message",
            placeholder="Enter a message to score",
            key="message_input",
            label_visibility="collapsed",
        )
        submitted = action.form_submit_button("Analyze", type="primary", width="stretch")

    presets = [
        "I feel so happy and excited about my new job",
        "The meeting starts at 4 PM",
        "I am nervous about tomorrow's exam",
    ]
    p_cols = st.columns(3)
    for col, sample in zip(p_cols, presets):
        col.button(
            sample,
            on_click=st.session_state.update,
            args=({"message_input": sample},),
            width="stretch",
        )

    if submitted and text.strip():
        r = predict(pipe, text, "single")
        render_metrics([
            ("Emotion", r["predicted_label"].title()),
            ("Confidence", f"{r['confidence']:.1%}"),
            ("Preprocess", f"{r['preprocess_ms']:.2f} ms"),
            ("Inference", f"{r['infer_ms']:.2f} ms"),
        ])
        terms = top_terms(pipe, r)
        if r["confidence"] < 0.50 or not terms:
            st.warning(f"Low confidence ({r['confidence']:.1%}). No neutral class exists in the training taxonomy.")

        col_l, col_r = st.columns([1.25, 1])
        with col_l.container(border=True):
            st.subheader("Class probabilities")
            render_probabilities(r["scores"])
        with col_r.container(border=True):
            st.subheader("Top feature weights")
            if terms:
                st.html(
                    "".join(
                        f'<div class="mp-term"><span>{escape(term)}</span><b>{weight:+.4f}</b></div>'
                        for term, weight in terms
                    )
                )
            else:
                st.info("No vocabulary terms matched.")
        st.html(f'<div class="mp-note">Normalized tokens: {escape(r["clean"]) or "(empty)"}</div>')
    elif submitted:
        st.warning("Enter a message to analyze.")

elif mode == "Test Stream":
    test_path = DATA_PROCESSED_DIR / "test.csv"
    if not test_path.exists():
        st.error("Missing processed test split. Run `python src/preprocess_text.py`.")
        st.stop()
    render_stream_mode(pd.read_csv(test_path), source_tag="stream", text_col="text")

else:
    if not BLUESKY_DEMO_PATH.exists():
        st.error("Missing Bluesky stream sample. Run `python scripts/capture_bluesky_sample.py`.")
        st.stop()
    bsky_df = pd.read_csv(BLUESKY_DEMO_PATH)
    render_stream_mode(bsky_df, source_tag="bluesky_stream", text_col="text", ts_col="captured_at_utc")
