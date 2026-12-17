"""Streamlit UI for RecallLens."""
import json
import uuid

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RecallLens", page_icon="🛡️", layout="centered")
st.title("RecallLens")
st.subheader("Unit-Level Product Recall Checker")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


def stream_chat(message: str, thread_id: str):
    """Yield content chunks from SSE stream."""
    with requests.post(
        f"{API_URL}/chat/stream",
        json={"message": message, "thread_id": thread_id},
        stream=True,
        timeout=120,
    ) as r:
        for line in r.iter_lines():
            if not line:
                continue
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].decode("utf-8")
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if data.get("type") == "result":
                yield data["content"]


if prompt := st.chat_input(
    "Describe your product (e.g., 'I have a Graco stroller from 2022')"
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Analyzing recall notices..."):
                response_text = ""
                placeholder = st.empty()
                for chunk in stream_chat(prompt, st.session_state.thread_id):
                    response_text = chunk
                    placeholder.markdown(response_text)
            st.session_state.messages.append(
                {"role": "assistant", "content": response_text}
            )
        except Exception as e:
            st.error(f"Could not reach backend. Is FastAPI running? Error: {e}")