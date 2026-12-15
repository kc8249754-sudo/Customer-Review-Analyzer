"""Streamlit UI for the Customer Review Analyzer.

Run:  streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

from analyzer import analyze, get_client, get_model
from prompts import STRATEGIES, STRATEGY_DESCRIPTIONS, build_messages

st.set_page_config(page_title="Customer Review Analyzer", page_icon="📝", layout="wide")


@st.cache_resource
def client():
    return get_client()


SAMPLES = {
    "Defect": "The headphones stopped working after just 9 days. Left earbud is completely dead.",
    "Sarcasm": "Wow, amazing. The charger melted on the first day. Best purchase of my life, truly.",
    "Mixed": "Great phone, the camera is superb! But it arrived two weeks late.",
    "Hinglish": "Product quality bahut accha hai, bilkul paisa vasool. Delivery bhi time pe aa gayi.",
}

# ------------------------------------------------------------- sidebar -----
st.sidebar.header("Settings")
strategy = st.sidebar.selectbox("Prompt strategy", STRATEGIES, index=len(STRATEGIES) - 1)
st.sidebar.caption(STRATEGY_DESCRIPTIONS[strategy])
temperature = st.sidebar.slider("Temperature", 0.0, 1.5, 0.0, 0.1)
top_p = st.sidebar.slider("Top-p", 0.05, 1.0, 1.0, 0.05)
st.sidebar.caption(f"Model: `{get_model()}` (change with LLM_MODEL)")
show_prompt = st.sidebar.checkbox("Show the exact prompt sent")

st.title("📝 Customer Review Analyzer")
st.write("Turns a raw customer review into sentiment, topics, a complaint category and a draft reply, "
         "so you can compare how different prompting strategies behave.")


def render(res, show_json=True):
    if res.error:
        st.error(res.error)
        return
    if res.schema_valid:
        p = res.parsed
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sentiment", str(p["sentiment"]).title())
        c2.metric("Rating", f"{p['rating_estimate']}/5")
        c3.metric("Category", str(p["complaint_category"]))
        c4.metric("Topics", ", ".join(p["topics"]))
        st.info(p["suggested_reply"])
    else:
        st.warning("Output did not match the schema: " + "; ".join(res.problems))
    st.caption(f"{res.prompt_tokens} prompt + {res.completion_tokens} completion tokens · "
               f"{res.latency_s}s")
    if show_json:
        with st.expander("Raw model output"):
            st.code(res.raw or "(empty)", language="json")


tab_single, tab_compare, tab_batch = st.tabs(["Single review", "Compare strategies", "Batch CSV"])

# ---------------------------------------------------------- single ---------
with tab_single:
    choice = st.radio("Try a sample", ["(write my own)"] + list(SAMPLES), horizontal=True)
    default = "" if choice == "(write my own)" else SAMPLES[choice]
    review = st.text_area("Customer review", value=default, height=120, key=f"single_{choice}")
    if st.button("Analyze", type="primary", disabled=not review.strip()):
        with st.spinner("Calling the model..."):
            res = analyze(review, strategy, temperature, top_p, client=client())
        render(res)
        if show_prompt:
            msgs, json_mode = build_messages(strategy, review)
            with st.expander(f"Prompt ({len(msgs)} messages, JSON mode: {json_mode})"):
                st.code(json.dumps(msgs, indent=2, ensure_ascii=False), language="json")

# --------------------------------------------------------- compare ---------
with tab_compare:
    cmp_review = st.text_area("Review to run through every strategy", height=100, key="cmp",
                              value=SAMPLES["Sarcasm"])
    chosen = st.multiselect("Strategies", STRATEGIES, default=STRATEGIES)
    if st.button("Run comparison", disabled=not (cmp_review.strip() and chosen)):
        cols = st.columns(len(chosen))
        for col, s in zip(cols, chosen):
            with col:
                st.subheader(s)
                with st.spinner("..."):
                    res = analyze(cmp_review, s, temperature, top_p, client=client())
                if res.schema_valid:
                    p = res.parsed
                    st.write(f"**{p['sentiment']}** · {p['rating_estimate']}/5")
                    st.write(f"Category: `{p['complaint_category']}`")
                    st.write(p["suggested_reply"])
                else:
                    st.warning("; ".join(res.problems))
                st.caption(f"{res.prompt_tokens + res.completion_tokens} tokens · {res.latency_s}s")

# ----------------------------------------------------------- batch ---------
with tab_batch:
    st.write("Upload a CSV with a `review` column.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        if "review" not in data.columns:
            st.error("CSV needs a column named 'review'.")
        else:
            limit = st.number_input("Max rows", 1, len(data), min(len(data), 20))
            if st.button("Analyze batch"):
                rows, bar = [], st.progress(0.0)
                for i, text in enumerate(data["review"].head(int(limit))):
                    r = analyze(str(text), strategy, temperature, top_p, client=client())
                    p = r.parsed or {}
                    rows.append({"review": text, "sentiment": p.get("sentiment"),
                                 "rating_estimate": p.get("rating_estimate"),
                                 "complaint_category": p.get("complaint_category"),
                                 "topics": ", ".join(p.get("topics", [])) if p else "",
                                 "suggested_reply": p.get("suggested_reply"),
                                 "schema_valid": r.schema_valid})
                    bar.progress((i + 1) / int(limit))
                out = pd.DataFrame(rows)
                st.dataframe(out, use_container_width=True)
                st.download_button("Download results", out.to_csv(index=False), "analysis.csv")
