"""Streamlit UI: upload a messy CSV, review the AI's cleaning plan, approve it, download the cleaned file."""
import os

import pandas as pd
import streamlit as st

import cleaner
import make_data

for _k in ("GROQ_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
    if not os.environ.get(_k):
        try:
            if _k in st.secrets:
                os.environ[_k] = st.secrets[_k]
        except Exception:  # noqa: BLE001 - no secrets file is fine
            pass

st.set_page_config(page_title="AI Data Cleaning Agent", page_icon="🧹", layout="wide")
st.title("🧹 AI Data Cleaning Agent")
st.caption("The AI proposes a cleaning plan from a menu of safe operations. You approve it, then it runs. It never runs AI-written code.")

if cleaner.get_provider() is None:
    st.warning("No API key found. Add GROQ_API_KEY (free at console.groq.com) as an environment variable or in Streamlit Secrets.")

up = st.file_uploader("Upload a CSV", type=["csv"])
use_demo = st.checkbox("Or use the demo file (530 messy customer rows)")
df = None
if up is not None:
    df = cleaner.load_csv(up)
elif use_demo:
    if not os.path.exists("data/dirty.csv"):
        make_data.main()
    df = cleaner.load_csv("data/dirty.csv")

if df is not None:
    if len(df) > 20000:
        st.error("Please upload a file with at most 20,000 rows.")
        st.stop()
    st.subheader("Before")
    st.dataframe(df.head(50), use_container_width=True)
    with st.expander("What the AI sees (the profile)"):
        st.text(cleaner.profile(df))

    if st.button("1. Ask the AI for a cleaning plan", type="primary"):
        try:
            with st.spinner("Planning..."):
                steps, notes, err = cleaner.make_plan(df)
            if err:
                st.error(f"The AI's plan could not be used: {err}")
            else:
                st.session_state["steps"], st.session_state["notes"] = steps, notes
        except Exception as e:  # noqa: BLE001 - e.g. bad key, no network
            st.error(f"Could not call the model: {e}")

    if st.session_state.get("steps"):
        st.subheader("Proposed plan")
        st.caption(st.session_state.get("notes", ""))
        st.json(st.session_state["steps"], expanded=False)
        if st.button("2. Approve and run", type="primary"):
            cleaned, log = cleaner.apply_plan(df, st.session_state["steps"])
            st.subheader("What changed")
            st.dataframe(pd.DataFrame(log), use_container_width=True)
            c1, c2 = st.columns(2)
            c1.metric("Rows before", len(df))
            c2.metric("Rows after", len(cleaned))
            st.subheader("After")
            st.dataframe(cleaned.head(50), use_container_width=True)
            st.download_button("Download cleaned CSV", cleaned.to_csv(index=False), "cleaned.csv", "text/csv")
