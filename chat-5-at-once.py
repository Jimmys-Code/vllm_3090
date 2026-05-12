#!/usr/bin/env python3
"""Five independent chat panels sharing one system prompt file per panel."""

import json
import os
from pathlib import Path

from flask import Flask, Response, request, jsonify

app = Flask(__name__)

API_URL = "http://localhost:8000/v1/chat/completions"
BASE_DIR = Path(__file__).parent
SYSTEM_PROMPT_FILES = {
    1: BASE_DIR / "system_prompt.txt",
    2: BASE_DIR / "system_prompt_2.txt",
    3: BASE_DIR / "system_prompt_3.txt",
    4: BASE_DIR / "system_prompt_4.txt",
    5: BASE_DIR / "system_prompt_5.txt",
}


def read_system_prompt(panel: int) -> str:
    path = SYSTEM_PROMPT_FILES.get(panel)
    if not path:
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


@app.route("/api/system_prompt", methods=["GET", "POST"])
def system_prompt():
    if request.method == "POST":
        body = request.json or {}
        panel = int(body.get("panel", 1))
        text = body.get("text", "")
        path = SYSTEM_PROMPT_FILES.get(panel)
        if not path:
            return jsonify({"ok": False, "error": "bad panel"}), 400
        path.write_text(text, encoding="utf-8")
        return jsonify({"ok": True, "panel": panel, "text": text})
    # GET → return all five
    return jsonify({str(p): read_system_prompt(p) for p in SYSTEM_PROMPT_FILES})


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.json or {}
    messages = body.get("messages", [])
    panel = int(body.get("panel", 1))

    api_messages = []
    sp = read_system_prompt(panel)
    if sp:
        api_messages.append({"role": "system", "content": sp})
    api_messages.extend(messages)

    payload = {
        "model": "",
        "messages": api_messages,
        "max_tokens": body.get("max_tokens", 4096),
        "temperature": body.get("temperature", 0.7),
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    import time
    import urllib.request
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    def stream():
        t_send = time.perf_counter()
        t_first = None
        t_last = None
        n_tokens = 0
        try:
            resp = urllib.request.urlopen(req, timeout=300)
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
                        ttft_ms = (t_first - t_send) * 1000 if t_first else None
                        gen_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else None
                        # gen-only TPS excludes the first token from the window
                        tps_gen = ((n_tokens - 1) / gen_s) if (gen_s and n_tokens > 1) else None
                        stats = {
                            "_stats": True,
                            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                            "gen_s": round(gen_s, 3) if gen_s is not None else None,
                            "tokens": n_tokens,
                            "tps_gen": round(tps_gen, 2) if tps_gen is not None else None,
                        }
                        yield f"data: {json.dumps(stats)}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    # detect a content-bearing delta to time TTFT and count tokens
                    try:
                        obj = json.loads(data)
                        delta = obj.get("choices", [{}])[0].get("delta", {})
                        if delta.get("content"):
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            t_last = now
                            n_tokens += 1
                    except Exception:
                        pass
                    yield f"data: {data}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/")
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chat × 5</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0a0a0a;color:#d4d4d4;display:flex;flex-direction:column;overflow:hidden}

#header{padding:10px 18px;background:#0d0d0d;border-bottom:1px solid #1a1a1a;display:flex;align-items:center;gap:10px;flex-shrink:0}
#header h1{font-size:14px;color:#fff;font-weight:600;letter-spacing:.3px}
#header .spacer{flex:1}
#header button{padding:6px 12px;background:#141414;border:1px solid #232323;color:#aaa;border-radius:6px;cursor:pointer;font-size:12px}
#header button:hover{background:#1c1c1c;color:#fff}

#sysbar{display:none;padding:10px 18px;background:#0d0d0d;border-bottom:1px solid #1a1a1a;gap:10px;align-items:flex-start;flex-shrink:0}
#sysbar.open{display:flex}
#sysbar label{font-size:10px;color:#666;text-transform:uppercase;letter-spacing:.6px;display:block;margin-bottom:4px}
#sysbar textarea{width:100%;background:#141414;border:1px solid #222;color:#d4d4d4;padding:8px 10px;border-radius:6px;font-size:12.5px;font-family:inherit;resize:vertical;min-height:54px;line-height:1.45}
#sysbar .grow{flex:1;min-width:0}
#sysbar .tabs{display:flex;gap:4px;margin-bottom:6px;flex-wrap:wrap}
#sysbar .tabs button{padding:5px 11px;background:#141414;border:1px solid #232323;color:#888;border-radius:6px;cursor:pointer;font-size:11.5px;font-weight:600;display:flex;align-items:center;gap:6px}
#sysbar .tabs button:hover{background:#1c1c1c;color:#fff}
#sysbar .tabs button.active{background:#1f1f1f;color:#fff;border-color:#3a3a3a}
#sysbar .tabs button .tdot{width:7px;height:7px;border-radius:50%}
#sysbar .tabs .tdot-1{background:#f87171}
#sysbar .tabs .tdot-2{background:#fbbf24}
#sysbar .tabs .tdot-3{background:#60a5fa}
#sysbar .tabs .tdot-4{background:#a78bfa}
#sysbar .tabs .tdot-5{background:#34d399}
#sysbar .actions{display:flex;flex-direction:column;gap:6px;align-items:stretch}
#sysbar .actions button{padding:7px 12px;background:#fff;color:#000;border:none;border-radius:6px;cursor:pointer;font-size:12px;font-weight:600}
#sysbar .actions .secondary{background:#1a1a1a;color:#aaa;border:1px solid #2a2a2a}
#sysbar .save-status{font-size:10.5px;color:#4ade80;height:14px;text-align:center}

#grid{flex:1;display:grid;grid-template-columns:repeat(5,1fr);gap:1px;background:#1a1a1a;min-height:0}
@media (max-width: 1400px){#grid{grid-template-columns:repeat(3,1fr);grid-auto-rows:1fr}}
@media (max-width: 900px){#grid{grid-template-columns:repeat(2,1fr)}}
@media (max-width: 600px){#grid{grid-template-columns:1fr}}
.panel{display:flex;flex-direction:column;background:#0a0a0a;min-height:0;min-width:0}
.panel-head{padding:8px 14px;background:#0d0d0d;border-bottom:1px solid #1a1a1a;display:flex;align-items:center;gap:8px;flex-shrink:0}
.panel-head .dot{width:8px;height:8px;border-radius:50%}
.panel-head .name{font-size:12px;color:#bbb;font-weight:600}
.panel-head .spacer{flex:1}
.panel-head button{padding:4px 9px;background:#141414;border:1px solid #232323;color:#777;border-radius:5px;cursor:pointer;font-size:11px}
.panel-head button:hover{background:#1c1c1c;color:#fff}

.panel-1 .dot{background:#f87171}
.panel-2 .dot{background:#fbbf24}
.panel-3 .dot{background:#60a5fa}
.panel-4 .dot{background:#a78bfa}
.panel-5 .dot{background:#34d399}

.messages{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:12px}
.msg{line-height:1.55;font-size:13px}
.msg.user .bubble{background:#1a1a2e;border:1px solid #252540;border-radius:14px 14px 4px 14px;padding:9px 12px;margin-left:auto;max-width:92%;width:fit-content}
.msg.assistant .bubble{background:#121212;border:1px solid #1c1c1c;border-radius:14px 14px 14px 4px;padding:9px 12px}
.msg .role{font-size:9.5px;color:#555;margin-bottom:3px;font-weight:600;text-transform:uppercase;letter-spacing:.6px}
.msg.user .role{text-align:right}
.msg .content code{background:#1a1a1a;padding:1px 5px;border-radius:3px;font-size:12px}
.msg .content pre{background:#0d0d0d;padding:10px;border-radius:7px;overflow-x:auto;margin:6px 0;border:1px solid #1a1a1a}
.msg .content pre code{background:none;padding:0}
.msg .content p{margin:.35em 0}.msg .content p:first-child{margin-top:0}.msg .content p:last-child{margin-bottom:0}
.msg .meta{font-size:9.5px;color:#444;margin-top:5px}
.cursor{animation:blink .7s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0}}

.input-area{padding:10px 12px;background:#0d0d0d;border-top:1px solid #1a1a1a;flex-shrink:0;display:flex;gap:7px;align-items:flex-end}
.input-area textarea{flex:1;background:#141414;border:1px solid #222;color:#d4d4d4;padding:8px 11px;border-radius:10px;font-size:13px;font-family:inherit;resize:none;min-height:38px;max-height:160px;line-height:1.45;min-width:0}
.input-area textarea:focus{outline:none;border-color:#444}
.input-area button{padding:8px 14px;background:#fff;color:#000;border:none;border-radius:10px;cursor:pointer;font-size:12.5px;font-weight:600;flex-shrink:0}
.input-area button:hover{background:#ddd}
.input-area button:disabled{opacity:.3;cursor:not-allowed}
</style>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
</head>
<body>

<div id="header">
  <h1>Chat × 5</h1>
  <span class="spacer"></span>
  <button onclick="toggleSysbar()">System Prompt</button>
  <button onclick="broadcast()">Send to All</button>
  <button onclick="clearAll()">Clear All</button>
</div>

<div id="sysbar">
  <div class="grow">
    <div class="tabs">
      <button data-tab="1" class="active" onclick="switchTab(1)"><span class="tdot tdot-1"></span>Chat 1</button>
      <button data-tab="2" onclick="switchTab(2)"><span class="tdot tdot-2"></span>Chat 2</button>
      <button data-tab="3" onclick="switchTab(3)"><span class="tdot tdot-3"></span>Chat 3</button>
      <button data-tab="4" onclick="switchTab(4)"><span class="tdot tdot-4"></span>Chat 4</button>
      <button data-tab="5" onclick="switchTab(5)"><span class="tdot tdot-5"></span>Chat 5</button>
    </div>
    <label id="sysLabel">Editing <code>system_prompt.txt</code> (Chat 1) — sent only to that panel</label>
    <textarea id="sysPrompt" rows="3" placeholder="You are a helpful assistant..."></textarea>
  </div>
  <div class="actions">
    <button onclick="saveSysPrompt()">Save</button>
    <button class="secondary" onclick="reloadSysPrompt()">Reload</button>
    <div class="save-status" id="saveStatus"></div>
  </div>
</div>

<div id="grid">
  <div class="panel panel-1" data-id="1">
    <div class="panel-head"><span class="dot"></span><span class="name">Chat 1</span><span class="spacer"></span><button onclick="clearPanel(1)">Clear</button></div>
    <div class="messages" id="msgs-1"></div>
    <div class="input-area">
      <textarea id="input-1" placeholder="Message Chat 1..." rows="1"></textarea>
      <button id="send-1" onclick="send(1)">Send</button>
    </div>
  </div>

  <div class="panel panel-2" data-id="2">
    <div class="panel-head"><span class="dot"></span><span class="name">Chat 2</span><span class="spacer"></span><button onclick="clearPanel(2)">Clear</button></div>
    <div class="messages" id="msgs-2"></div>
    <div class="input-area">
      <textarea id="input-2" placeholder="Message Chat 2..." rows="1"></textarea>
      <button id="send-2" onclick="send(2)">Send</button>
    </div>
  </div>

  <div class="panel panel-3" data-id="3">
    <div class="panel-head"><span class="dot"></span><span class="name">Chat 3</span><span class="spacer"></span><button onclick="clearPanel(3)">Clear</button></div>
    <div class="messages" id="msgs-3"></div>
    <div class="input-area">
      <textarea id="input-3" placeholder="Message Chat 3..." rows="1"></textarea>
      <button id="send-3" onclick="send(3)">Send</button>
    </div>
  </div>

  <div class="panel panel-4" data-id="4">
    <div class="panel-head"><span class="dot"></span><span class="name">Chat 4</span><span class="spacer"></span><button onclick="clearPanel(4)">Clear</button></div>
    <div class="messages" id="msgs-4"></div>
    <div class="input-area">
      <textarea id="input-4" placeholder="Message Chat 4..." rows="1"></textarea>
      <button id="send-4" onclick="send(4)">Send</button>
    </div>
  </div>

  <div class="panel panel-5" data-id="5">
    <div class="panel-head"><span class="dot"></span><span class="name">Chat 5</span><span class="spacer"></span><button onclick="clearPanel(5)">Clear</button></div>
    <div class="messages" id="msgs-5"></div>
    <div class="input-area">
      <textarea id="input-5" placeholder="Message Chat 5..." rows="1"></textarea>
      <button id="send-5" onclick="send(5)">Send</button>
    </div>
  </div>
</div>

<script>
const STORAGE_PREFIX = 'chat5_history_';
const PANELS = [1, 2, 3, 4, 5];
const state = {
  1: { messages: [], streaming: false },
  2: { messages: [], streaming: false },
  3: { messages: [], streaming: false },
  4: { messages: [], streaming: false },
  5: { messages: [], streaming: false },
};

function escHtml(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function renderMd(t){try{return marked.parse(t)}catch(e){return escHtml(t)}}

function loadHistory(){
  for (const id of PANELS){
    try{
      const raw = localStorage.getItem(STORAGE_PREFIX+id);
      if (raw) state[id].messages = JSON.parse(raw);
    }catch(e){}
    renderPanel(id);
  }
}
function saveHistory(id){
  localStorage.setItem(STORAGE_PREFIX+id, JSON.stringify(state[id].messages));
}

function renderPanel(id){
  const c = document.getElementById('msgs-'+id);
  c.innerHTML = '';
  for (const m of state[id].messages){
    appendMessage(id, m.role, m.content, false);
  }
}

function appendMessage(id, role, content, scroll=true){
  const c = document.getElementById('msgs-'+id);
  const div = document.createElement('div');
  div.className = 'msg '+role;
  div.innerHTML = `<div class="role">${role}</div><div class="bubble"><div class="content">${renderMd(content)}</div></div>`;
  c.appendChild(div);
  if (scroll) c.scrollTop = c.scrollHeight;
  return div;
}

function autoResize(el){el.style.height='auto';el.style.height=Math.min(el.scrollHeight,160)+'px'}

for (const id of PANELS){
  const ta = document.getElementById('input-'+id);
  ta.addEventListener('input', function(){autoResize(this)});
  ta.addEventListener('keydown', function(e){
    if (e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); send(id); }
  });
}

function toggleSysbar(){document.getElementById('sysbar').classList.toggle('open')}

const sysPrompts = {1:'', 2:'', 3:'', 4:'', 5:''};
let activeTab = 1;
const FILE_NAMES = {
  1:'system_prompt.txt',
  2:'system_prompt_2.txt',
  3:'system_prompt_3.txt',
  4:'system_prompt_4.txt',
  5:'system_prompt_5.txt',
};

function applyTabUI(){
  document.querySelectorAll('#sysbar .tabs button').forEach(b=>{
    b.classList.toggle('active', Number(b.dataset.tab) === activeTab);
  });
  document.getElementById('sysPrompt').value = sysPrompts[activeTab] || '';
  document.getElementById('sysLabel').innerHTML =
    `Editing <code>${FILE_NAMES[activeTab]}</code> (Chat ${activeTab}) — sent only to that panel`;
}

function captureCurrentTab(){
  // pull whatever's in the textarea into the in-memory cache for the active tab
  sysPrompts[activeTab] = document.getElementById('sysPrompt').value;
}

function switchTab(id){
  captureCurrentTab();
  activeTab = id;
  applyTabUI();
}

async function loadSysPrompt(){
  try{
    const r = await fetch('/api/system_prompt');
    const j = await r.json();
    for (const id of PANELS){
      sysPrompts[id] = j[String(id)] || '';
    }
    applyTabUI();
  }catch(e){}
}
async function saveSysPrompt(){
  captureCurrentTab();
  const text = sysPrompts[activeTab];
  const status = document.getElementById('saveStatus');
  status.style.color = '#4ade80';
  try{
    await fetch('/api/system_prompt', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({panel: activeTab, text})
    });
    status.textContent = `saved (chat ${activeTab})`;
    setTimeout(()=>status.textContent='', 1500);
  }catch(e){ status.textContent = 'error'; status.style.color='#f87171' }
}
async function reloadSysPrompt(){
  await loadSysPrompt();
  const status = document.getElementById('saveStatus');
  status.style.color = '#4ade80';
  status.textContent = 'reloaded all';
  setTimeout(()=>status.textContent='', 1200);
}

// keep textarea edits cached so switching tabs doesn't lose unsaved changes
document.getElementById('sysPrompt').addEventListener('input', captureCurrentTab);

function clearPanel(id){
  state[id].messages = [];
  saveHistory(id);
  renderPanel(id);
}
function clearAll(){ for (const id of PANELS) clearPanel(id); }

function broadcast(){
  // pick the first non-empty input; send to all panels with that text
  let text = '';
  for (const id of PANELS){
    const v = document.getElementById('input-'+id).value.trim();
    if (v){ text = v; break; }
  }
  if (!text){
    text = prompt('Message to send to all 5 panels:');
    if (!text) return;
  }
  for (const id of PANELS){
    const ta = document.getElementById('input-'+id);
    ta.value = text;
    send(id);
  }
}

async function send(id){
  const s = state[id];
  if (s.streaming) return;
  const input = document.getElementById('input-'+id);
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  autoResize(input);

  s.messages.push({role:'user', content:text});
  saveHistory(id);
  appendMessage(id, 'user', text);

  s.streaming = true;
  document.getElementById('send-'+id).disabled = true;

  const c = document.getElementById('msgs-'+id);
  const div = document.createElement('div');
  div.className = 'msg assistant';
  div.innerHTML = '<div class="role">assistant</div><div class="bubble"><div class="content"><span class="cursor">\\u258c</span></div><div class="meta"></div></div>';
  c.appendChild(div);
  const contentEl = div.querySelector('.content');
  const metaEl = div.querySelector('.meta');
  c.scrollTop = c.scrollHeight;

  let fullText = '';
  let stats = null;

  try{
    const resp = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({
        panel: id,
        messages: s.messages,
        temperature: 0.7,
        max_tokens: 4096,
      }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    outer: while (true){
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream:true});
      while (buf.includes('\\n')){
        const idx = buf.indexOf('\\n');
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx+1);
        if (!line.startsWith('data: ')) continue;
        const data = line.slice(6);
        if (data === '[DONE]') break outer;
        try{
          const obj = JSON.parse(data);
          if (obj.error){ fullText += obj.error; break outer; }
          if (obj._stats){ stats = obj; continue; }
          const delta = obj.choices?.[0]?.delta;
          if (delta?.content){
            fullText += delta.content;
            contentEl.innerHTML = renderMd(fullText) + '<span class="cursor">\\u258c</span>';
            c.scrollTop = c.scrollHeight;
          }
        }catch(e){}
      }
    }
  }catch(e){
    fullText += '\\n\\nError: ' + e.message;
  }

  contentEl.innerHTML = renderMd(fullText || '*(empty)*');
  if (stats){
    const ttft = stats.ttft_ms != null ? `${stats.ttft_ms.toFixed(0)}ms` : '?';
    const tps  = stats.tps_gen  != null ? `${stats.tps_gen.toFixed(1)} tok/s` : '?';
    const gen  = stats.gen_s    != null ? `${stats.gen_s.toFixed(2)}s gen` : '';
    metaEl.textContent = `${stats.tokens} tok | ${tps} | TTFT ${ttft} | ${gen} (server-measured)`;
  } else {
    metaEl.textContent = '(no stats)';
  }

  s.messages.push({role:'assistant', content: fullText});
  saveHistory(id);

  s.streaming = false;
  document.getElementById('send-'+id).disabled = false;
  input.focus();
}

loadHistory();
loadSysPrompt();
</script>
</body>
</html>"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8505, debug=False, threaded=True)
