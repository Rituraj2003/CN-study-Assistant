"""Clean, user-facing Streamlit chat UI for the Computer Networks Study Assistant.

All developer observability, retrieval scores, guardrail reasons, and errors are
recorded silently on the backend in logs/traces.jsonl (inspect via
`python -m src.observability.tracer`).
"""

from __future__ import annotations

import streamlit as st

from src.agent.pipeline import run_cn_agent
from src.config import get_api_key_status
from src.ingest.index import get_index_manifest

st.set_page_config(
    page_title="Computer Networks Study Assistant",
    page_icon="🌐",
    layout="centered",
)

st.title("🌐 Computer Networks Study Assistant")
st.caption("Ask questions about protocols, routing, transport, link layer, and CN lab concepts.")

with st.sidebar:
    st.header("💡 Sample Questions")
    sample_questions = [
        "Explain TCP slow start and congestion avoidance.",
        "Compare Go-Back-N and Selective Repeat.",
        "How does FIFO / named pipe IPC work in our lab notes?",
        "What is the difference between a router and a link-layer switch?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["pending_prompt"] = q

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask any Computer Networks question...")
prompt = st.session_state.pop("pending_prompt", None) or user_input

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not get_index_manifest() or not get_api_key_status()[0]:
            msg_text = (
                "The study assistant is not ready yet. "
                "Please ask the administrator to finish backend setup."
            )
            st.warning(msg_text)
            st.session_state["messages"].append({"role": "assistant", "content": msg_text})
        else:
            with st.spinner("Searching your Computer Networks materials..."):
                result = run_cn_agent(prompt)

            answer = result.get("answer", "Sorry, I could not generate a response.")
            if result.get("status") == "error":
                st.error(answer)
            else:
                st.markdown(answer)

            st.session_state["messages"].append({"role": "assistant", "content": answer})
