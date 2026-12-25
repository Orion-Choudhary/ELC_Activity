"""Run with streamlit run app/streamlit_app.py from the project root."""
import sys
import time
from html import escape
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED_DIR, LABEL_ID_TO_NAME, PIPELINE_PATH
from src.m5_live import predict, top_terms

st.set_page_config(page_title="Mood Pulse", page_icon="💬", layout="wide")
COLORS = dict(joy="#008578", sadness="#3974ca", anger="#d94944",
              love="#c03c85", fear="#7751c7", surprise="#bd7800")
st.html((Path(__file__).with_name("pulse.html")).read_text(encoding="utf8"))


def metrics(items):
    cards = "".join(f"<div><small>{label}</small><strong>{value}</strong></div>"
                    for label, value in items)
    st.html(f'<div class="pulse-stats">{cards}</div>')


def distribution(scores):
    bars = []
    for label, score in sorted(scores.items(), key=lambda pair: -pair[1]):
        bars.append(f'<div class="pulse-row"><span>{label.title()}</span>'
                    f'<div><i style="width:{score:.3%};background:{COLORS[label]}"></i></div>'
                    f'<b>{score:.1%}</b></div>')
    st.html('<div class="pulse-bars">' + "".join(bars) + '</div>')


def plot_history(history):
    frame = pd.DataFrame(history).rename(columns=str.title)
    frame["Message"] = range(1, len(frame)+1)
    long = frame.melt("Message", var_name="Emotion", value_name="Count")
    chart = alt.Chart(long).mark_line(strokeWidth=2.5, point=len(frame) < 3).encode(
        x=alt.X("Message:Q", scale=alt.Scale(domain=[1, max(2, len(frame))], nice=False),
                axis=alt.Axis(tickMinStep=1, tickCount=8, grid=False)),
        y=alt.Y("Count:Q", title="Rolling count", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Emotion:N", scale=alt.Scale(
            domain=[k.title() for k in COLORS], range=list(COLORS.values())),
            legend=alt.Legend(orient="bottom", title=None, columns=3)),
        tooltip=["Message:Q", "Emotion:N", "Count:Q"]
    ).properties(height=330)
    st.altair_chart(chart, width="stretch")


@st.cache_resource
def load_model(modified):
    return joblib.load(PIPELINE_PATH)


if not PIPELINE_PATH.exists():
    st.error("Model missing. Run python src/m3_train.py and refresh.")
    st.stop()
pipe = load_model(PIPELINE_PATH.stat().st_mtime_ns)
mode = st.segmented_control("Input", ["Single message", "Test stream"],
                            default="Single message", required=True,
                            width="stretch", label_visibility="collapsed")
if mode == "Single message":
    with st.form("single"):
        st.markdown("**How does this message sound?**")
        entry, action = st.columns([5, 1], vertical_alignment="bottom")
        text = entry.text_input("Message", placeholder="Type a message or choose an example below…",
                                key="message", label_visibility="collapsed")
        submit = action.form_submit_button("Analyze", type="primary", width="stretch")
    if not submit:
        st.caption("Try an example")
        examples = ["I feel so happy and excited about my new job",
                    "The meeting starts at 4 PM", "I’m nervous about tomorrow’s exam"]
        for col, example in zip(st.columns(3), examples):
            col.button(example, on_click=st.session_state.update,
                       args=({"message": example},), width="stretch")
        st.caption("The model scores six emotions. It has no neutral option, so factual messages can get uncertain predictions.")
    if submit and text.strip():
        r = predict(pipe, text, "single")
        metrics([("Predicted emotion", r["predicted_label"].title()),
                 ("Confidence", f"{r['confidence']:.1%}"),
                 ("Preprocessing", f"{r['preprocess_ms']:.2f} ms"),
                 ("Inference", f"{r['infer_ms']:.2f} ms")])
        terms = top_terms(pipe, r)
        if r["confidence"] < .5 or not terms:
            st.warning("Uncertain result. The model has no neutral class and must choose an emotion.")
        left, right = st.columns([1.25, 1])
        with left.container(border=True):
            st.subheader("Emotion probabilities")
            distribution(r["scores"])
        with right.container(border=True):
            st.subheader("Top word contributions")
            st.caption("Positive weights support the predicted emotion.")
            if terms:
                st.html("".join(f'<div class="pulse-term">{escape(term)}<b>{weight:+.4f}</b></div>'
                                for term, weight in terms))
            else:
                st.info("No recognized terms in the message.")
        st.html(f'<div class="pulse-caption">Cleaned input &nbsp; · &nbsp; {escape(r["clean"]) or "No words remaining"}</div>')
    elif submit:
        st.warning("Enter a message first.")
else:
    path = DATA_PROCESSED_DIR / "test.csv"
    if not path.exists():
        st.error("Run python src/preprocess_text.py to generate the test split.")
        st.stop()
    data = pd.read_csv(path)
    with st.container(border=True):
        a, b, c, d, e = st.columns([1, 1.2, 1, 1.4, 1], vertical_alignment="center")
        size = c.selectbox("Window size", [10, 20])
        count = a.number_input("Messages", size, len(data), 30)
        pace = b.slider("Pause (seconds)", .1, 1., .1, .1)
        threshold = d.slider("Anger + fear limit (%)", 0, 100, 20)
        replay = e.button("Start replay", type="primary", width="stretch")
    if not replay:
        st.info(f"Replay {count} messages from the test dataset. After {size} messages, an alert appears when anger and fear together exceed {threshold}% of the latest {size} predictions.")
    if replay:
        panel = st.empty()
        history = []
        labels = []
        start = time.perf_counter()
        for n, text in enumerate(data.text.iloc[:count], 1):
            r = predict(pipe, text, "stream")
            labels.append(r["predicted_label"])
            window = labels[-size:]
            counts = {k: window.count(k) for k in LABEL_ID_TO_NAME.values()}
            history.append(counts)
            share = (counts["anger"] + counts["fear"]) / len(window)
            with panel.container():
                metrics([("Messages", f"{n} / {count}"),
                         ("Latest prediction", labels[-1].title()),
                         ("Processing", f"{r['total_ms']:.2f} ms"),
                         ("Replay speed", f"{(n-1)/(time.perf_counter()-start):.1f} / s" if n > 1 else "—")])
                st.html(f'<div class="pulse-message"><small>Test dataset · Message #{n} · '
                        f'{r["confidence"]:.1%} confidence</small>“{escape(text)}”</div>')
                if len(window) < size:
                    st.info("Filling the first window…")
                elif share * 100 > threshold:
                    st.error(f"Spike alert • Anger and fear account for {share:.0%} of the last {size} messages.")
                else:
                    st.success(f"Within threshold • Anger and fear account for {share:.0%}.")
                with st.container(border=True):
                    st.subheader("Emotion trends")
                    plot_history(history)
            if n < count:
                time.sleep(pace)
