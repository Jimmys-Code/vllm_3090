#!/usr/bin/env python3
"""Flask chat app with streaming, expert prompt switching, and cache metrics."""

import json
import time
from pathlib import Path

import requests
from flask import Flask, Response, request, jsonify

app = Flask(__name__)
app.secret_key = "vllm-chat-secret-key"

VLLM_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "cyankiwi/Qwen3.5-27B-AWQ-4bit"

# Load expert prompts
BASE_DIR = Path(__file__).parent
EXPERTS = {}
for f in sorted(BASE_DIR.glob("expert_*.txt")):
    name = f.stem.replace("expert_", "").replace("_", " ").title()
    EXPERTS[f.stem] = {"name": name, "prompt": f.read_text()}

# Also include the original system prompt
EXPERTS["system_prompt"] = {
    "name": "Original (NQ Solar)",
    "prompt": (BASE_DIR / "system_prompt.txt").read_text(),
}

HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Expert Cache Tester</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #1a1a2e; color: #e0e0e0; height: 100vh; display: flex; }

/* Sidebar */
#sidebar { width: 300px; background: #16213e; border-right: 1px solid #0f3460; display: flex; flex-direction: column; padding: 16px; gap: 12px; overflow-y: auto; }
#sidebar h2 { font-size: 14px; color: #e94560; text-transform: uppercase; letter-spacing: 1px; margin-top: 8px; }
#sidebar h3 { font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: 1px; margin-top: 12px; }
.expert-btn { padding: 10px 14px; border-radius: 8px; border: 1px solid #0f3460; background: #1a1a2e; color: #e0e0e0; font-size: 13px; cursor: pointer; text-align: left; transition: all 0.15s; }
.expert-btn:hover { border-color: #e94560; color: #fff; }
.expert-btn.active { border-color: #e94560; background: #e94560; color: #fff; }
.expert-btn .expert-name { font-weight: 600; }
.expert-btn .expert-size { font-size: 11px; color: #888; margin-top: 2px; }
.expert-btn.active .expert-size { color: #ffcdd2; }
.action-btn { padding: 10px 14px; border-radius: 8px; border: 1px solid #0f3460; background: transparent; color: #e0e0e0; font-size: 13px; cursor: pointer; text-align: center; font-weight: 600; transition: all 0.15s; }
.action-btn:hover { border-color: #e94560; color: #e94560; }
.action-btn.danger { border-color: #ff5252; color: #ff5252; }
.action-btn.danger:hover { background: #ff5252; color: #fff; }
.action-btn.primary { border-color: #4caf50; color: #4caf50; }
.action-btn.primary:hover { background: #4caf50; color: #fff; }

/* Metrics panel */
#metrics { background: #0d1b2a; border-radius: 8px; padding: 12px; font-family: monospace; font-size: 12px; line-height: 1.8; }
#metrics .metric-row { display: flex; justify-content: space-between; }
#metrics .metric-label { color: #888; }
#metrics .metric-value { color: #4caf50; font-weight: 600; }
#metrics .metric-value.slow { color: #ff9800; }
#metrics .metric-value.cold { color: #ff5252; }

/* Main chat area */
#main { flex: 1; display: flex; flex-direction: column; }
#header { padding: 12px 24px; background: #16213e; border-bottom: 1px solid #0f3460; display: flex; justify-content: space-between; align-items: center; }
#header h1 { font-size: 16px; color: #e94560; }
#header #active-expert { font-size: 13px; color: #888; }
#messages { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; }
.msg { max-width: 75%; padding: 12px 16px; border-radius: 12px; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; font-size: 15px; }
.msg.user { align-self: flex-end; background: #0f3460; color: #fff; border-bottom-right-radius: 4px; }
.msg.assistant { align-self: flex-start; background: #16213e; color: #e0e0e0; border-bottom-left-radius: 4px; border: 1px solid #0f3460; }
.msg.system-msg { align-self: center; background: transparent; color: #888; font-size: 12px; font-style: italic; border: 1px dashed #333; padding: 8px 16px; }
.stats { align-self: flex-start; font-size: 11px; color: #666; padding: 2px 16px; font-family: monospace; }
#input-area { padding: 16px 24px; background: #16213e; border-top: 1px solid #0f3460; display: flex; gap: 12px; }
#input-area textarea { flex: 1; padding: 12px; border-radius: 8px; border: 1px solid #0f3460; background: #1a1a2e; color: #e0e0e0; font-size: 15px; font-family: inherit; resize: none; outline: none; min-height: 48px; max-height: 120px; }
#input-area textarea:focus { border-color: #e94560; }
#input-area button { padding: 12px 24px; border-radius: 8px; border: none; background: #e94560; color: #fff; font-size: 15px; cursor: pointer; font-weight: 600; }
#input-area button:hover { background: #c73650; }
#input-area button:disabled { background: #555; cursor: not-allowed; }

/* Log */
#cache-log { background: #0d1b2a; border-radius: 8px; padding: 10px; font-family: monospace; font-size: 11px; line-height: 1.6; max-height: 200px; overflow-y: auto; color: #aaa; }
#cache-log .log-entry { border-bottom: 1px solid #1a1a2e; padding: 3px 0; }
#cache-log .log-time { color: #555; }
#cache-log .log-fast { color: #4caf50; }
#cache-log .log-slow { color: #ff9800; }
#cache-log .log-cold { color: #ff5252; }
</style>
</head>
<body>

<div id="sidebar">
  <h2>Expert Prompts</h2>
  <div id="expert-list"></div>

  <h3>Actions</h3>
  <button class="action-btn primary" onclick="warmCache()">Warm Cache (send hi)</button>
  <button class="action-btn" onclick="clearChat()">Clear Chat History</button>
  <button class="action-btn danger" onclick="clearCacheDir()">Clear Disk Cache</button>

  <h3>Last Request Metrics</h3>
  <div id="metrics">
    <div class="metric-row"><span class="metric-label">TTFT:</span><span class="metric-value" id="m-ttft">-</span></div>
    <div class="metric-row"><span class="metric-label">TPS:</span><span class="metric-value" id="m-tps">-</span></div>
    <div class="metric-row"><span class="metric-label">Tokens:</span><span class="metric-value" id="m-tokens">-</span></div>
    <div class="metric-row"><span class="metric-label">Total time:</span><span class="metric-value" id="m-total">-</span></div>
    <div class="metric-row"><span class="metric-label">Prompt tokens:</span><span class="metric-value" id="m-prompt">-</span></div>
    <div class="metric-row"><span class="metric-label">Expert:</span><span class="metric-value" id="m-expert">-</span></div>
  </div>

  <h3>Cache Test Log</h3>
  <div id="cache-log"></div>
</div>

<div id="main">
  <div id="header">
    <h1>Expert Cache Tester</h1>
    <span id="active-expert">No expert selected</span>
  </div>
  <div id="messages"></div>
  <div id="input-area">
    <textarea id="input" placeholder="Type a message..." rows="1"></textarea>
    <button id="send" onclick="sendMessage()">Send</button>
  </div>
</div>

<script>
const messagesDiv = document.getElementById('messages');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
let history = [];
let currentExpert = null;
let experts = EXPERTS_JSON;

// Build expert buttons
const expertList = document.getElementById('expert-list');
for (const [key, info] of Object.entries(experts)) {
  const btn = document.createElement('button');
  btn.className = 'expert-btn';
  btn.dataset.key = key;
  btn.innerHTML = '<div class="expert-name">' + info.name + '</div><div class="expert-size">' + (info.prompt_size / 1024).toFixed(1) + ' KB / ~' + info.approx_tokens + ' tokens</div>';
  btn.onclick = () => selectExpert(key);
  expertList.appendChild(btn);
}

function selectExpert(key) {
  currentExpert = key;
  history = [];
  messagesDiv.innerHTML = '';
  document.querySelectorAll('.expert-btn').forEach(b => b.classList.remove('active'));
  document.querySelector('[data-key="' + key + '"]').classList.add('active');
  document.getElementById('active-expert').textContent = experts[key].name;
  addSystemMsg('Switched to: ' + experts[key].name + ' (' + experts[key].approx_tokens + ' prompt tokens)');
  input.focus();
}

function addSystemMsg(text) {
  const div = document.createElement('div');
  div.className = 'msg system-msg';
  div.textContent = text;
  messagesDiv.appendChild(div);
  messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

function addMessage(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  messagesDiv.appendChild(div);
  messagesDiv.scrollTop = messagesDiv.scrollHeight;
  return div;
}

function logEntry(text, cls) {
  const log = document.getElementById('cache-log');
  const now = new Date().toLocaleTimeString('en-AU', {hour12: false});
  const entry = document.createElement('div');
  entry.className = 'log-entry';
  entry.innerHTML = '<span class="log-time">' + now + '</span> <span class="' + (cls||'') + '">' + text + '</span>';
  log.insertBefore(entry, log.firstChild);
}

function updateMetrics(data) {
  const ttftEl = document.getElementById('m-ttft');
  ttftEl.textContent = data.ttft + ' ms';
  ttftEl.className = 'metric-value' + (data.ttft > 500 ? ' cold' : data.ttft > 200 ? ' slow' : '');
  document.getElementById('m-tps').textContent = data.tps + ' tok/s';
  document.getElementById('m-tokens').textContent = data.tokens;
  document.getElementById('m-total').textContent = data.total + ' ms';
  document.getElementById('m-prompt').textContent = data.prompt_tokens || '-';
  document.getElementById('m-expert').textContent = data.expert;
}

input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 120) + 'px';
});

async function sendMessage(text) {
  if (!currentExpert) { addSystemMsg('Select an expert first!'); return; }
  if (!text) text = input.value.trim();
  if (!text) return;
  input.value = '';
  input.style.height = 'auto';
  sendBtn.disabled = true;

  addMessage('user', text);
  history.push({role: 'user', content: text});

  const assistantDiv = addMessage('assistant', '');
  let fullText = '';
  const startTime = performance.now();
  let ttft = null;
  let tokenCount = 0;
  let promptTokens = null;

  try {
    const resp = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({messages: history, expert: currentExpert})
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
          if (parsed.usage) promptTokens = parsed.usage.prompt_tokens;
          if (token) {
            tokenCount++;
            if (ttft === null) ttft = performance.now() - startTime;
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
  const genTime = ttft ? (totalTime - ttft) / 1000 : 0;
  const tps = genTime > 0 ? ((tokenCount - 1) / genTime).toFixed(1) : '0';
  const ttftRound = ttft ? Math.round(ttft) : 0;
  const totalRound = Math.round(totalTime);

  const statsDiv = document.createElement('div');
  statsDiv.className = 'stats';
  statsDiv.textContent = 'TTFT: ' + ttftRound + 'ms | ' + tps + ' tok/s | ' + tokenCount + ' tokens | ' + totalRound + 'ms total';
  messagesDiv.appendChild(statsDiv);
  messagesDiv.scrollTop = messagesDiv.scrollHeight;

  const metrics = {ttft: ttftRound, tps: tps, tokens: tokenCount, total: totalRound, prompt_tokens: promptTokens, expert: experts[currentExpert].name};
  updateMetrics(metrics);

  const logCls = ttftRound > 500 ? 'log-cold' : ttftRound > 200 ? 'log-slow' : 'log-fast';
  logEntry(experts[currentExpert].name + ' | TTFT: ' + ttftRound + 'ms | ' + tps + ' tok/s', logCls);

  history.push({role: 'assistant', content: fullText});
  sendBtn.disabled = false;
  input.focus();
}

async function warmCache() {
  if (!currentExpert) { addSystemMsg('Select an expert first!'); return; }
  addSystemMsg('Warming cache for ' + experts[currentExpert].name + '...');
  const oldHistory = [...history];
  history = [];
  await sendMessage('hi');
  history = oldHistory;
  addSystemMsg('Cache warm complete.');
}

function clearChat() {
  history = [];
  messagesDiv.innerHTML = '';
  addSystemMsg('Chat history cleared. Expert: ' + (currentExpert ? experts[currentExpert].name : 'none'));
  input.focus();
}

async function clearCacheDir() {
  addSystemMsg('Clearing disk cache...');
  try {
    const resp = await fetch('/clear-cache', {method: 'POST'});
    const data = await resp.json();
    addSystemMsg('Disk cache cleared. Removed ' + data.removed + ' files.');
    logEntry('Cache cleared (' + data.removed + ' files)', 'log-cold');
  } catch (err) {
    addSystemMsg('Error clearing cache: ' + err.message);
  }
}

// Auto-select first expert
const firstKey = Object.keys(experts)[0];
if (firstKey) selectExpert(firstKey);

input.focus();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    # Build expert info for frontend (without full prompt text)
    expert_info = {}
    for key, info in EXPERTS.items():
        expert_info[key] = {
            "name": info["name"],
            "prompt_size": len(info["prompt"]),
            "approx_tokens": len(info["prompt"]) // 4,  # rough estimate
        }
    html = HTML.replace("EXPERTS_JSON", json.dumps(expert_info))
    return html


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    expert_key = data.get("expert", "system_prompt")
    system_prompt = EXPERTS.get(expert_key, EXPERTS["system_prompt"])["prompt"]
    messages = [{"role": "system", "content": system_prompt}] + data["messages"]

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


@app.route("/clear-cache", methods=["POST"])
def clear_cache():
    import shutil

    cache_dir = Path.home() / "kv_cache_store"
    removed = 0
    if cache_dir.exists():
        for f in cache_dir.iterdir():
            if f.is_file():
                f.unlink()
                removed += 1
            elif f.is_dir():
                shutil.rmtree(f)
                removed += 1
    return jsonify({"removed": removed})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5010)
