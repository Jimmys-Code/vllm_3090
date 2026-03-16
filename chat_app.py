import streamlit as st
import requests
import json
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5-20k"
SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.txt").read_text()

st.set_page_config(page_title="Qwen3.5 Chat", page_icon="🧠", layout="wide")
st.title("Qwen3.5-9B Chat")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        api_messages += [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": api_messages,
                    "stream": True,
                    "think": False,
                },
                stream=True,
                timeout=120,
            )
            resp.raise_for_status()

            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    full_response += token
                    placeholder.markdown(full_response + "▌")
                if chunk.get("done"):
                    break

        except requests.exceptions.ConnectionError:
            full_response = "**Error:** Cannot connect to Ollama at `localhost:11434`. Is it running?"
        except Exception as e:
            full_response = f"**Error:** {e}"

        placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
