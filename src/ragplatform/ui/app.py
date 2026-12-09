"""Streamlit chat UI for the platform API.

Run:  streamlit run src/ragplatform/ui/app.py   (expects the API at API_URL, default
http://localhost:8000)
"""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Support Intelligence", layout="wide")
st.title("Support Intelligence Assistant")
st.caption("Ask product questions (answered with RAG + citations) or analytics questions "
           "about support tickets (answered with text-to-SQL).")


def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=180, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"API error on {path}: {e}")
        return None


with st.sidebar:
    st.header("Status")
    health = api("GET", "/health")
    if health:
        st.write(f"LLM: `{health['llm_provider']}` / `{health['llm_model']}`")
        st.write(f"Embeddings: `{health['embedding_provider']}`")
        st.write("Knowledge base ready" if health["knowledge_base_ready"]
                 else "Run the pipeline first")
    st.header("Options")
    route = st.selectbox("Route", ["auto", "docs", "analytics"])
    rewrite = st.checkbox("Query rewriting (LLM)")
    rerank = st.checkbox("Re-ranking (LLM)")
    st.header("Ticket KPIs")
    metrics = api("GET", "/metrics/tickets") if health and health["warehouse_ready"] else None
    if metrics:
        t = metrics["totals"]
        c1, c2 = st.columns(2)
        c1.metric("Tickets", t["tickets"])
        c2.metric("Open", t["open_tickets"])
        c1.metric("Avg CSAT", t["avg_csat"])
        c2.metric("Avg resolution (h)", t["avg_resolution_hours"])
        st.bar_chart(pd.DataFrame(metrics["by_category"]).set_index("category")["tickets"])

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

question = st.chat_input("e.g. How do I get a refund?  or  Average CSAT by plan")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        payload = {"question": question, "rewrite": rewrite, "rerank": rerank}
        if route != "auto":
            payload["route"] = route
        out = api("POST", "/ask", json=payload)
        if out:
            st.markdown(out["answer"] or "_no answer_")
            st.caption(f"route: **{out['route']}** - {out['route_reason']} - "
                       f"{out['latency_ms']} ms")
            d = out["details"]
            if out["route"] == "analytics":
                st.code(d.get("sql") or "", language="sql")
                if d.get("rows"):
                    st.dataframe(pd.DataFrame(d["rows"]))
            else:
                with st.expander(f"Sources ({len(d['citations'])} cited)"):
                    for c in d["citations"]:
                        st.markdown(f"**[{c['index']}] {c['title']} > {c['section']}** "
                                    f"_({c['source_type']})_\n\n> {c['snippet']}")
            st.session_state.history.append({"role": "assistant", "content": out["answer"]})
