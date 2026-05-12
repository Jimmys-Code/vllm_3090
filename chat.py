#!/usr/bin/env python3
"""Single-user chat interface for testing LLM models. All-in-one Flask app."""

from flask import Flask, Response, request, jsonify
import json

app = Flask(__name__)

API_URL = "http://localhost:8000/v1/chat/completions"

@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.json
    messages = body.get("messages", [])
    system_prompt = body.get("system_prompt", "")

    api_messages = []
    if system_prompt:
        api_messages.append({"role": "system", "content": system_prompt})
    api_messages.extend(messages)

    payload = {
        "model": "",
        "messages": api_messages,
        "max_tokens": body.get("max_tokens", 4096),
        "temperature": body.get("temperature", 0.7),
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    import urllib.request
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    def stream():
        try:
            resp = urllib.request.urlopen(req, timeout=120)
            buf = ""
            for chunk in iter(lambda: resp.read(1).decode(), ""):
                buf += chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        yield "data: [DONE]\n\n"
                        return
                    yield f"data: {data}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/")
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chat</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0a0a0a;color:#d4d4d4;height:100vh;display:flex;flex-direction:column}

#header{padding:10px 20px;background:#111;border-bottom:1px solid #222;display:flex;align-items:center;gap:12px;flex-shrink:0}
#header h1{font-size:15px;color:#fff;font-weight:600}
#header button{padding:6px 14px;background:#1a1a1a;border:1px solid #333;color:#888;border-radius:6px;cursor:pointer;font-size:12px}
#header button:hover{background:#222;color:#fff}

#settings{display:none;padding:12px 20px;background:#0d0d0d;border-bottom:1px solid #1a1a1a;flex-shrink:0}
#settings label{font-size:11px;color:#666;text-transform:uppercase;letter-spacing:.5px;display:block;margin-bottom:3px}
#settings textarea,#settings input{width:100%;background:#141414;border:1px solid #222;color:#d4d4d4;padding:8px 10px;border-radius:6px;font-size:13px;font-family:inherit;margin-bottom:8px}
#settings textarea{resize:vertical;min-height:50px}
.settings-row{display:flex;gap:12px}
.settings-row>div{flex:1}

#messages{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:16px}
.msg{max-width:720px;width:100%;margin:0 auto;line-height:1.6}
.msg.user .bubble{background:#1a1a2e;border:1px solid #252540;border-radius:16px 16px 4px 16px;padding:12px 16px;margin-left:auto;max-width:80%;width:fit-content}
.msg.assistant .bubble{background:#141414;border:1px solid #1e1e1e;border-radius:16px 16px 16px 4px;padding:12px 16px}
.msg .role{font-size:11px;color:#555;margin-bottom:4px;font-weight:600;text-transform:uppercase;letter-spacing:.5px}
.msg.user .role{text-align:right}
.msg .content{font-size:14px}
.msg .content p{margin:.4em 0}.msg .content p:first-child{margin-top:0}.msg .content p:last-child{margin-bottom:0}
.msg .content code{background:#1a1a1a;padding:1px 5px;border-radius:3px;font-size:13px}
.msg .content pre{background:#0d0d0d;padding:12px;border-radius:8px;overflow-x:auto;margin:8px 0;border:1px solid #1a1a1a}
.msg .content pre code{background:none;padding:0}
.cursor{animation:blink .7s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0}}
.msg .meta{font-size:10px;color:#444;margin-top:6px}

#input-area{padding:12px 20px;background:#0d0d0d;border-top:1px solid #1a1a1a;flex-shrink:0}
#input-wrap{max-width:720px;margin:0 auto;display:flex;gap:8px;align-items:flex-end}
#input-wrap textarea{flex:1;background:#141414;border:1px solid #222;color:#d4d4d4;padding:10px 14px;border-radius:12px;font-size:14px;font-family:inherit;resize:none;min-height:44px;max-height:200px;line-height:1.5}
#input-wrap textarea:focus{outline:none;border-color:#444}
#send-btn{padding:10px 18px;background:#fff;color:#000;border:none;border-radius:12px;cursor:pointer;font-size:13px;font-weight:600;flex-shrink:0}
#send-btn:hover{background:#ddd}
#send-btn:disabled{opacity:.3;cursor:not-allowed}
</style>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
</head>
<body>

<div id="header">
  <h1>Chat</h1>
  <button onclick="toggleSettings()">Settings</button>
  <button onclick="clearChat()">Clear</button>
</div>

<div id="settings">
  <label>System Prompt</label>
  <textarea id="sysPrompt" rows="2" placeholder="You are a helpful assistant..."></textarea>
  <div class="settings-row">
    <div>
      <label>Temperature</label>
      <input type="number" id="temp" value="0.7" min="0" max="2" step="0.1">
    </div>
    <div>
      <label>Max Tokens</label>
      <input type="number" id="maxTok" value="4096" min="64" max="16384" step="64">
    </div>
  </div>
</div>

<div id="messages"></div>

<div id="input-area">
  <div id="input-wrap">
    <textarea id="userInput" placeholder="Send a message..." rows="1"
      onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send()}"></textarea>
    <button id="send-btn" onclick="send()">Send</button>
  </div>
</div>

<script>
const STORAGE_KEY = 'chat_history';
const SETTINGS_KEY = 'chat_settings';
let messages = [];
let streaming = false;

function loadState() {
  try {
    const h = localStorage.getItem(STORAGE_KEY);
    if (h) messages = JSON.parse(h);
    const s = localStorage.getItem(SETTINGS_KEY);
    if (s) {
      const settings = JSON.parse(s);
      if (settings.sysPrompt) document.getElementById('sysPrompt').value = settings.sysPrompt;
      if (settings.temp) document.getElementById('temp').value = settings.temp;
      if (settings.maxTok) document.getElementById('maxTok').value = settings.maxTok;
    }
  } catch(e) {}
  renderAll();
}

function saveState() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
  localStorage.setItem(SETTINGS_KEY, JSON.stringify({
    sysPrompt: document.getElementById('sysPrompt').value,
    temp: document.getElementById('temp').value,
    maxTok: document.getElementById('maxTok').value,
  }));
}

function toggleSettings() {
  const el = document.getElementById('settings');
  el.style.display = el.style.display === 'none' ? 'block' : 'none';
}

function clearChat() {
  messages = [];
  saveState();
  renderAll();
}

function escHtml(s) { const d=document.createElement('div');d.textContent=s;return d.innerHTML; }
function renderMd(t) { try{return marked.parse(t)}catch(e){return escHtml(t)} }

function renderAll() {
  const container = document.getElementById('messages');
  container.innerHTML = '';
  for (const m of messages) {
    appendMessage(m.role, m.content, false);
  }
}

function appendMessage(role, content, scroll=true) {
  const container = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = `<div class="role">${role}</div><div class="bubble"><div class="content">${renderMd(content)}</div></div>`;
  container.appendChild(div);
  if (scroll) container.scrollTop = container.scrollHeight;
  return div;
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 200) + 'px';
}

document.getElementById('userInput').addEventListener('input', function() { autoResize(this); });

async function send() {
  if (streaming) return;
  const input = document.getElementById('userInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  autoResize(input);

  messages.push({role: 'user', content: text});
  saveState();
  appendMessage('user', text);

  streaming = true;
  document.getElementById('send-btn').disabled = true;

  const container = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'msg assistant';
  div.innerHTML = '<div class="role">assistant</div><div class="bubble"><div class="content"><span class="cursor">\\u258c</span></div><div class="meta"></div></div>';
  container.appendChild(div);
  const contentEl = div.querySelector('.content');
  const metaEl = div.querySelector('.meta');
  container.scrollTop = container.scrollHeight;

  let fullText = '';
  let tokenCount = 0;
  const t0 = performance.now();
  let tFirst = null;

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        messages: messages.slice(0, -0 || undefined),
        system_prompt: document.getElementById('sysPrompt').value,
        temperature: parseFloat(document.getElementById('temp').value),
        max_tokens: parseInt(document.getElementById('maxTok').value),
      }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});

      while (buf.includes('\\n')) {
        const idx = buf.indexOf('\\n');
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);

        if (!line.startsWith('data: ')) continue;
        const data = line.slice(6);
        if (data === '[DONE]') break;

        try {
          const obj = JSON.parse(data);
          if (obj.error) { fullText += obj.error; break; }
          const delta = obj.choices?.[0]?.delta;
          if (delta?.content) {
            if (!tFirst) tFirst = performance.now();
            fullText += delta.content;
            tokenCount++;
            contentEl.innerHTML = renderMd(fullText) + '<span class="cursor">\\u258c</span>';
            container.scrollTop = container.scrollHeight;
          }
        } catch(e) {}
      }
    }
  } catch(e) {
    fullText += '\\n\\nError: ' + e.message;
  }

  const elapsed = (performance.now() - t0) / 1000;
  const ttft = tFirst ? ((tFirst - t0) / 1000).toFixed(2) : '?';
  const tps = elapsed > 0 ? (tokenCount / elapsed).toFixed(1) : '0';

  contentEl.innerHTML = renderMd(fullText || '*(empty)*');
  metaEl.textContent = `${tokenCount} tokens | ${tps} tok/s | TTFT ${ttft}s | ${elapsed.toFixed(1)}s total`;

  messages.push({role: 'assistant', content: fullText});
  saveState();

  streaming = false;
  document.getElementById('send-btn').disabled = false;
  document.getElementById('userInput').focus();
}

loadState();
</script>
</body>
</html>"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8502, debug=False, threaded=True)
