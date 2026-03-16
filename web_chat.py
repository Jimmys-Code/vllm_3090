#!/usr/bin/env python3
"""Minimal Flask chat app with streaming — talks to vLLM OpenAI API."""

import json
from pathlib import Path

import requests
from flask import Flask, Response, request, session

app = Flask(__name__)
app.secret_key = "vllm-chat-secret-key"

VLLM_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "cyankiwi/Qwen3.5-27B-AWQ-4bit"
SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.txt").read_text()

HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NQ Solar Chat</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #1a1a2e; color: #e0e0e0; height: 100vh; display: flex; flex-direction: column; }
#header { padding: 16px 24px; background: #16213e; border-bottom: 1px solid #0f3460; text-align: center; }
#header h1 { font-size: 18px; color: #e94560; }
#messages { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; }
.msg { max-width: 75%; padding: 12px 16px; border-radius: 12px; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; font-size: 15px; }
.msg.user { align-self: flex-end; background: #0f3460; color: #fff; border-bottom-right-radius: 4px; }
.msg.assistant { align-self: flex-start; background: #16213e; color: #e0e0e0; border-bottom-left-radius: 4px; border: 1px solid #0f3460; }
.stats { align-self: flex-start; font-size: 11px; color: #666; padding: 2px 16px; font-family: monospace; }
#input-area { padding: 16px 24px; background: #16213e; border-top: 1px solid #0f3460; display: flex; gap: 12px; }
#input-area textarea { flex: 1; padding: 12px; border-radius: 8px; border: 1px solid #0f3460; background: #1a1a2e; color: #e0e0e0; font-size: 15px; font-family: inherit; resize: none; outline: none; min-height: 48px; max-height: 120px; }
#input-area textarea:focus { border-color: #e94560; }
#input-area button { padding: 12px 24px; border-radius: 8px; border: none; background: #e94560; color: #fff; font-size: 15px; cursor: pointer; font-weight: 600; }
#input-area button:hover { background: #c73650; }
#input-area button:disabled { background: #555; cursor: not-allowed; }
#clear-btn { padding: 8px 16px; border-radius: 6px; border: 1px solid #0f3460; background: transparent; color: #888; font-size: 13px; cursor: pointer; }
#clear-btn:hover { color: #e94560; border-color: #e94560; }
</style>
</head>
<body>
<div id="header">
  <h1>NQ Solar Chat</h1>
</div>
<div id="messages"></div>
<div id="input-area">
  <textarea id="input" placeholder="Type a message..." rows="1"></textarea>
  <button id="send" onclick="sendMessage()">Send</button>
  <button id="clear-btn" onclick="clearChat()">Clear</button>
</div>
<script>
const messagesDiv = document.getElementById('messages');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
let history = [];

input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 120) + 'px';
});

function addMessage(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  messagesDiv.appendChild(div);
  messagesDiv.scrollTop = messagesDiv.scrollHeight;
  return div;
}

async function sendMessage() {
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  input.style.height = 'auto';
  sendBtn.disabled = true;

  addMessage('user', text);
  history.push({role: 'user', content: text});

  const assistantDiv = addMessage('assistant', '');
  let fullText = '';
  const PUNCT = /[.,!?;:\\n]/;
  const startTime = performance.now();
  let ttft = null;
  let ttpunct = null;
  let tokenCount = 0;

  try {
    const resp = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({messages: history})
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      const chunk = decoder.decode(value, {stream: true});
      const lines = chunk.split('\\n');
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const data = line.slice(6);
        if (data === '[DONE]') continue;
        try {
          const parsed = JSON.parse(data);
          const token = parsed.choices?.[0]?.delta?.content || '';
          if (token) {
            tokenCount++;
            if (ttft === null) ttft = performance.now() - startTime;
            if (ttpunct === null && PUNCT.test(token)) ttpunct = performance.now() - startTime;
            fullText += token;
            assistantDiv.textContent = fullText;
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
          }
        } catch {}
      }
    }
  } catch (err) {
    fullText = 'Error: ' + err.message;
    assistantDiv.textContent = fullText;
  }

  const totalTime = performance.now() - startTime;
  if (ttpunct === null) ttpunct = totalTime;
  const genTime = ttft ? (totalTime - ttft) / 1000 : 0;
  const tps = genTime > 0 ? ((tokenCount - 1) / genTime).toFixed(1) : '0';

  const statsDiv = document.createElement('div');
  statsDiv.className = 'stats';
  statsDiv.textContent = 'TTFT: ' + (ttft ? Math.round(ttft) : '-') + 'ms | TTPunct: ' + Math.round(ttpunct) + 'ms | ' + tps + ' tok/s | ' + tokenCount + ' tokens';
  messagesDiv.appendChild(statsDiv);
  messagesDiv.scrollTop = messagesDiv.scrollHeight;

  history.push({role: 'assistant', content: fullText});
  sendBtn.disabled = false;
  input.focus();
}

function clearChat() {
  history = [];
  messagesDiv.innerHTML = '';
  input.focus();
}

input.focus();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return HTML


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + data["messages"]

    def stream():
        resp = requests.post(
            VLLM_URL,
            json={
                "model": MODEL,
                "messages": messages,
                "max_tokens": 2048,
                "temperature": 0.7,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            stream=True,
            timeout=120,
        )
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                yield line.decode() + "\n"

    return Response(stream(), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
