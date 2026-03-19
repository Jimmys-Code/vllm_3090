from flask import Flask, Response, request, jsonify
import subprocess
import json
import time

app = Flask(__name__)

@app.route("/")
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dual Chat</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0a0a0a; color: #d4d4d4; height: 100vh; display: flex; }
#sidebar { width: 260px; background: #111; padding: 20px; border-right: 1px solid #222; flex-shrink: 0; display: flex; flex-direction: column; gap: 16px; overflow-y: auto; }
#sidebar h2 { color: #fff; font-size: 17px; margin-bottom: 4px; }
#sidebar label { display: block; font-size: 13px; color: #888; margin-bottom: 4px; }
#sidebar input[type=text], #sidebar input[type=range] { width: 100%; }
#sidebar input[type=text] { background: #1a1a1a; border: 1px solid #333; color: #d4d4d4; padding: 8px; border-radius: 6px; font-size: 13px; }
#sidebar input[type=range] { accent-color: #fff; }
.toggle-row { display: flex; align-items: center; justify-content: space-between; }
.toggle { position: relative; width: 44px; height: 24px; flex-shrink: 0; }
.toggle input { opacity: 0; width: 0; height: 0; }
.toggle .slider { position: absolute; inset: 0; background: #333; border-radius: 12px; cursor: pointer; transition: .2s; }
.toggle .slider:before { content: ''; position: absolute; width: 18px; height: 18px; left: 3px; bottom: 3px; background: #fff; border-radius: 50%; transition: .2s; }
.toggle input:checked + .slider { background: #fff; }
.toggle input:checked + .slider:before { transform: translateX(20px); background: #000; }
button.clear { width: 100%; padding: 8px; background: #222; border: 1px solid #333; color: #ccc; border-radius: 6px; cursor: pointer; font-size: 14px; }
button.clear:hover { background: #333; }
#main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
#chat-panels { flex: 1; display: flex; gap: 0; overflow: hidden; }
.chat-panel { flex: 1; display: flex; flex-direction: column; min-width: 0; border-right: 1px solid #222; }
.chat-panel:last-child { border-right: none; }
.chat-header { padding: 10px 16px; background: #111; border-bottom: 1px solid #222; display: flex; justify-content: space-between; align-items: center; }
.chat-header h3 { font-size: 14px; color: #fff; }
.token-badge { font-size: 11px; color: #888; background: #1a1a1a; border: 1px solid #333; padding: 3px 8px; border-radius: 10px; }
.token-badge span { color: #aaa; font-weight: 600; }
.messages { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px; }
.msg { max-width: 90%; padding: 10px 14px; border-radius: 10px; line-height: 1.5; word-wrap: break-word; white-space: pre-wrap; font-size: 14px; }
.msg.user { align-self: flex-end; background: #1e1e1e; border: 1px solid #333; }
.msg.assistant { align-self: flex-start; background: #141414; border: 1px solid #222; }
.msg .thinking { background: #0e0e0e; border: 1px solid #252525; border-radius: 8px; padding: 10px; margin-bottom: 8px; font-size: 13px; color: #777; }
.msg .thinking summary { cursor: pointer; color: #999; font-weight: 600; font-size: 12px; text-transform: uppercase; }
.msg .stats { font-size: 11px; color: #555; margin-top: 8px; }
.msg .content p { margin: 0.5em 0; }
.msg .content p:first-child { margin-top: 0; }
.msg .content p:last-child { margin-bottom: 0; }
.msg .content code { background: #1a1a1a; padding: 2px 5px; border-radius: 3px; font-size: 13px; }
.msg .content pre { background: #0e0e0e; padding: 12px; border-radius: 6px; overflow-x: auto; margin: 8px 0; border: 1px solid #1e1e1e; }
.msg .content pre code { background: none; padding: 0; }
#input-area { padding: 12px 16px; background: #111; border-top: 1px solid #222; display: flex; gap: 8px; align-items: flex-end; }
#input-area textarea { flex: 1; background: #1a1a1a; border: 1px solid #333; color: #d4d4d4; padding: 10px; border-radius: 8px; font-size: 14px; font-family: inherit; resize: none; min-height: 44px; max-height: 120px; }
.send-btn { padding: 10px 16px; border: none; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; white-space: nowrap; }
.send-btn:disabled { opacity: 0.4; cursor: not-allowed; }
.send-a { background: #3b82f6; color: #fff; }
.send-a:hover:not(:disabled) { background: #2563eb; }
.send-b { background: #8b5cf6; color: #fff; }
.send-b:hover:not(:disabled) { background: #7c3aed; }
.send-both { background: #fff; color: #000; }
.send-both:hover:not(:disabled) { background: #ddd; }
.cursor { animation: blink 0.8s infinite; }
@keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0; } }
.section-label { font-size: 11px; color: #555; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
</style>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
</head>
<body>

<div id="sidebar">
  <h2>Dual Chat</h2>

  <div class="section-label">Chat A</div>
  <div>
    <label>API URL</label>
    <input type="text" id="apiUrlA" value="http://localhost:8000/v1/chat/completions">
  </div>
  <div>
    <label>Model</label>
    <input type="text" id="modelNameA" value="cyankiwi/Qwen3.5-27B-AWQ-4bit">
  </div>

  <div class="section-label">Chat B</div>
  <div>
    <label>API URL</label>
    <input type="text" id="apiUrlB" value="http://localhost:8000/v1/chat/completions">
  </div>
  <div>
    <label>Model</label>
    <input type="text" id="modelNameB" value="cyankiwi/Qwen3.5-27B-AWQ-4bit">
  </div>

  <div class="section-label">Shared Settings</div>
  <div>
    <label>Temperature: <span id="tempVal">0.70</span></label>
    <input type="range" id="temperature" min="0" max="2" step="0.05" value="0.7"
           oninput="document.getElementById('tempVal').textContent=parseFloat(this.value).toFixed(2)">
  </div>
  <div class="toggle-row">
    <label>Enable Thinking</label>
    <label class="toggle"><input type="checkbox" id="thinking"><span class="slider"></span></label>
  </div>
  <div>
    <label>Max Tokens: <span id="maxTokVal">4096</span></label>
    <input type="range" id="maxTokens" min="256" max="16384" step="256" value="4096"
           oninput="document.getElementById('maxTokVal').textContent=this.value">
  </div>
  <button class="clear" onclick="clearChat('A')">Clear Chat A</button>
  <button class="clear" onclick="clearChat('B')">Clear Chat B</button>
  <button class="clear" onclick="clearChat('A');clearChat('B')">Clear Both</button>
</div>

<div id="main">
  <div id="chat-panels">
    <div class="chat-panel" id="panelA">
      <div class="chat-header">
        <h3 style="color:#3b82f6">Chat A</h3>
        <div class="token-badge">Tokens: <span id="tokensA">0</span></div>
      </div>
      <div class="messages" id="messagesA"></div>
    </div>
    <div class="chat-panel" id="panelB">
      <div class="chat-header">
        <h3 style="color:#8b5cf6">Chat B</h3>
        <div class="token-badge">Tokens: <span id="tokensB">0</span></div>
      </div>
      <div class="messages" id="messagesB"></div>
    </div>
  </div>
  <div id="input-area">
    <textarea id="userInput" placeholder="Send a message..." rows="1"
              onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendToBoth()}"></textarea>
    <button class="send-btn send-a" id="sendBtnA" onclick="sendTo('A')">Send A</button>
    <button class="send-btn send-b" id="sendBtnB" onclick="sendTo('B')">Send B</button>
    <button class="send-btn send-both" id="sendBtnBoth" onclick="sendToBoth()">Send Both</button>
  </div>
</div>

<script>
const chats = {
  A: { messages: [], totalTokens: 0, busy: false },
  B: { messages: [], totalTokens: 0, busy: false },
};

function clearChat(id) {
  chats[id].messages.length = 0;
  chats[id].totalTokens = 0;
  document.getElementById('messages' + id).innerHTML = '';
  document.getElementById('tokens' + id).textContent = '0';
}

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

function renderMarkdown(text) {
  try { return marked.parse(text); }
  catch(e) { return escapeHtml(text); }
}

function updateTokens(id) {
  document.getElementById('tokens' + id).textContent = chats[id].totalTokens.toLocaleString();
}

function getConfig(id) {
  return {
    api_url: document.getElementById('apiUrl' + id).value,
    model: document.getElementById('modelName' + id).value,
    temperature: parseFloat(document.getElementById('temperature').value),
    max_tokens: parseInt(document.getElementById('maxTokens').value),
    enable_thinking: document.getElementById('thinking').checked,
  };
}

function setBusy(id, busy) {
  chats[id].busy = busy;
  const anyBusy = chats.A.busy || chats.B.busy;
  document.getElementById('sendBtnA').disabled = chats.A.busy;
  document.getElementById('sendBtnB').disabled = chats.B.busy;
  document.getElementById('sendBtnBoth').disabled = anyBusy;
}

function sendTo(id) {
  const input = document.getElementById('userInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  sendToChat(id, text);
}

function sendToBoth() {
  const input = document.getElementById('userInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  sendToChat('A', text);
  sendToChat('B', text);
}

async function sendToChat(id, text) {
  const chat = chats[id];
  const container = document.getElementById('messages' + id);

  chat.messages.push({ role: 'user', content: text });

  // User message bubble
  const userDiv = document.createElement('div');
  userDiv.className = 'msg user';
  userDiv.innerHTML = '<div class="content">' + renderMarkdown(text) + '</div>';
  container.appendChild(userDiv);
  container.scrollTop = container.scrollHeight;

  setBusy(id, true);

  const config = getConfig(id);
  const apiMessages = chat.messages.map(m => ({ role: m.role, content: m.content }));

  const payload = {
    model: config.model,
    messages: apiMessages,
    max_tokens: config.max_tokens,
    temperature: config.temperature,
    enable_thinking: config.enable_thinking,
    api_url: config.api_url,
  };

  // Assistant bubble
  const div = document.createElement('div');
  div.className = 'msg assistant';
  const thinkingDetails = document.createElement('details');
  thinkingDetails.className = 'thinking';
  thinkingDetails.innerHTML = '<summary>Thinking</summary>';
  thinkingDetails.style.display = 'none';
  const thinkingContent = document.createElement('div');
  thinkingDetails.appendChild(thinkingContent);
  div.appendChild(thinkingDetails);

  const contentDiv = document.createElement('div');
  contentDiv.className = 'content';
  contentDiv.innerHTML = '<span class="cursor">\u258c</span>';
  div.appendChild(contentDiv);

  const statsDiv = document.createElement('div');
  statsDiv.className = 'stats';
  div.appendChild(statsDiv);

  container.appendChild(div);
  container.scrollTop = container.scrollHeight;

  let thinkingText = '';
  let contentText = '';

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });

      while (buf.includes('\\n')) {
        const idx = buf.indexOf('\\n');
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);

        if (!line.startsWith('data: ')) continue;
        const data = line.slice(6);
        if (data === '[DONE]') continue;

        try {
          const obj = JSON.parse(data);

          if (obj.type === 'thinking') {
            thinkingText += obj.text;
            thinkingDetails.style.display = '';
            thinkingDetails.open = true;
            thinkingContent.innerHTML = renderMarkdown(thinkingText) + '<span class="cursor">\u258c</span>';
          } else if (obj.type === 'content') {
            if (thinkingDetails.open) thinkingDetails.open = false;
            thinkingContent.innerHTML = renderMarkdown(thinkingText);
            contentText += obj.text;
            contentDiv.innerHTML = renderMarkdown(contentText) + '<span class="cursor">\u258c</span>';
          } else if (obj.type === 'stats') {
            statsDiv.textContent = obj.text;
          } else if (obj.type === 'usage') {
            chat.totalTokens = obj.total_tokens || 0;
            updateTokens(id);
          }
          container.scrollTop = container.scrollHeight;
        } catch(e) {}
      }
    }
  } catch(e) {
    contentText = 'Error: ' + e.message;
  }

  // Final render
  thinkingContent.innerHTML = renderMarkdown(thinkingText);
  contentDiv.innerHTML = renderMarkdown(contentText || '*(empty response)*');
  if (!thinkingText) thinkingDetails.style.display = 'none';

  chat.messages.push({ role: 'assistant', content: contentText, thinking: thinkingText || null });
  setBusy(id, false);
  container.scrollTop = container.scrollHeight;
}
</script>

</body>
</html>"""


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.json
    api_url = body.get("api_url", "http://localhost:8000/v1/chat/completions")
    payload = json.dumps({
        "model": body.get("model", "cyankiwi/Qwen3.5-27B-AWQ-4bit"),
        "messages": body["messages"],
        "max_tokens": body.get("max_tokens", 4096),
        "temperature": body.get("temperature", 0.7),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": body.get("enable_thinking", True)},
    })

    curl_args = ["curl", "-s", "-N", api_url,
                 "-H", "Content-Type: application/json",
                 "-d", payload]
    if api_url.startswith("https"):
        curl_args.insert(3, "-k")

    def generate():
        t_start = time.perf_counter()
        t_first_token = None
        usage_data = None

        proc = subprocess.Popen(curl_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        buf = ""
        for chunk in iter(lambda: proc.stdout.read(1), ""):
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.strip()
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)

                    if obj.get("usage"):
                        usage_data = obj["usage"]

                    choices = obj.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})

                    rc = delta.get("reasoning_content") or ""
                    if rc:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        yield f"data: {json.dumps({'type': 'thinking', 'text': rc})}\n\n"

                    c = delta.get("content") or ""
                    if c:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        yield f"data: {json.dumps({'type': 'content', 'text': c})}\n\n"
                except (json.JSONDecodeError, KeyError):
                    continue

        t_end = time.perf_counter()
        proc.wait()

        # Build stats
        parts = []
        ttft = (t_first_token - t_start) if t_first_token else None
        if ttft is not None:
            parts.append(f"TTFT: {ttft:.2f}s")
        if usage_data:
            ct = usage_data.get("completion_tokens", 0)
            pt = usage_data.get("prompt_tokens", 0)
            tt = usage_data.get("total_tokens", pt + ct)
            parts.append(f"Prompt: {pt} tok")
            parts.append(f"Completion: {ct} tok")
            if ct > 0 and t_first_token:
                gen_time = t_end - t_first_token
                tps = ct / gen_time if gen_time > 0 else 0
                parts.append(f"Speed: {tps:.1f} tok/s")
            # Send usage event so frontend can track context size
            yield f"data: {json.dumps({'type': 'usage', 'total_tokens': tt, 'prompt_tokens': pt, 'completion_tokens': ct})}\n\n"
        else:
            parts.append(f"Duration: {t_end - t_start:.2f}s")

        yield f"data: {json.dumps({'type': 'stats', 'text': ' | '.join(parts)})}\n\n"
        yield "data: [DONE]\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8501, debug=True)
