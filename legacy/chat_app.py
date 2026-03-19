#!/usr/bin/env python3
"""Flask chat app with streaming and metrics."""

import json
import time
from pathlib import Path
from flask import Flask, render_template_string, request, Response, stream_with_context
import httpx

app = Flask(__name__)

SYSTEM_PROMPT_FILE = Path(__file__).parent / "system_prompt.txt"
SYSTEM_PROMPT = SYSTEM_PROMPT_FILE.read_text() if SYSTEM_PROMPT_FILE.exists() else ""

API_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "cyankiwi/Qwen3.5-27B-AWQ-4bit"

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Chat</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #212121;
            color: #ececec;
            height: 100vh;
            display: flex;
            flex-direction: column;
        }

        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 20px 0;
        }

        .messages {
            max-width: 768px;
            margin: 0 auto;
            padding: 0 20px;
        }

        .message {
            padding: 20px 0;
            line-height: 1.7;
            font-size: 15px;
        }

        .message.user {
            color: #ececec;
        }

        .message.assistant {
            background: #2f2f2f;
            margin: 0 -20px;
            padding: 20px;
            border-radius: 8px;
        }

        .message-label {
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 8px;
            color: #888;
        }

        .message.user .message-label {
            color: #888;
        }

        .message.assistant .message-label {
            color: #10a37f;
        }

        .message-content {
            white-space: pre-wrap;
            word-wrap: break-word;
        }

        .metrics {
            font-size: 12px;
            color: #666;
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid #444;
            font-family: 'SF Mono', Monaco, 'Courier New', monospace;
        }

        .metrics span {
            margin-right: 16px;
        }

        .metrics .value {
            color: #10a37f;
        }

        .metrics .value.warn {
            color: #f0b429;
        }

        .metrics .value.bad {
            color: #ef4444;
        }

        .input-container {
            border-top: 1px solid #333;
            padding: 20px;
            background: #212121;
        }

        .input-wrapper {
            max-width: 768px;
            margin: 0 auto;
            position: relative;
        }

        textarea {
            width: 100%;
            padding: 16px 50px 16px 16px;
            border: 1px solid #444;
            border-radius: 12px;
            background: #2f2f2f;
            color: #ececec;
            font-size: 15px;
            font-family: inherit;
            resize: none;
            outline: none;
            line-height: 1.5;
        }

        textarea:focus {
            border-color: #10a37f;
        }

        textarea::placeholder {
            color: #666;
        }

        button {
            position: absolute;
            right: 12px;
            bottom: 12px;
            width: 32px;
            height: 32px;
            border: none;
            border-radius: 6px;
            background: #10a37f;
            color: white;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: background 0.2s;
        }

        button:hover {
            background: #0d8c6d;
        }

        button:disabled {
            background: #444;
            cursor: not-allowed;
        }

        button svg {
            width: 16px;
            height: 16px;
        }

        .typing-cursor {
            display: inline-block;
            width: 2px;
            height: 1em;
            background: #10a37f;
            margin-left: 2px;
            animation: blink 1s infinite;
            vertical-align: text-bottom;
        }

        @keyframes blink {
            0%, 50% { opacity: 1; }
            51%, 100% { opacity: 0; }
        }

        .empty-state {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100%;
            color: #666;
            font-size: 18px;
        }
    </style>
</head>
<body>
    <div class="chat-container" id="chatContainer">
        <div class="messages" id="messages">
            <div class="empty-state" id="emptyState">Send a message to start chatting</div>
        </div>
    </div>

    <div class="input-container">
        <div class="input-wrapper">
            <textarea
                id="input"
                placeholder="Message..."
                rows="1"
                onkeydown="handleKeydown(event)"
            ></textarea>
            <button id="sendBtn" onclick="sendMessage()">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z"/>
                </svg>
            </button>
        </div>
    </div>

    <script>
        const messages = [];
        let isStreaming = false;

        function handleKeydown(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        }

        function autoResize(textarea) {
            textarea.style.height = 'auto';
            textarea.style.height = Math.min(textarea.scrollHeight, 200) + 'px';
        }

        document.getElementById('input').addEventListener('input', function() {
            autoResize(this);
        });

        async function sendMessage() {
            const input = document.getElementById('input');
            const text = input.value.trim();
            if (!text || isStreaming) return;

            isStreaming = true;
            document.getElementById('sendBtn').disabled = true;
            document.getElementById('emptyState')?.remove();

            messages.push({ role: 'user', content: text });
            addMessageToUI('user', text);

            input.value = '';
            autoResize(input);

            const assistantDiv = addMessageToUI('assistant', '', true);
            const contentDiv = assistantDiv.querySelector('.message-content');

            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ messages: messages })
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let fullResponse = '';
                let metrics = null;

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    const chunk = decoder.decode(value);
                    const lines = chunk.split('\\n');

                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const data = line.slice(6);
                            if (data === '[DONE]') continue;

                            try {
                                const parsed = JSON.parse(data);
                                if (parsed.token) {
                                    fullResponse += parsed.token;
                                    contentDiv.innerHTML = escapeHtml(fullResponse) + '<span class="typing-cursor"></span>';
                                    scrollToBottom();
                                }
                                if (parsed.metrics) {
                                    metrics = parsed.metrics;
                                }
                            } catch (e) {}
                        }
                    }
                }

                contentDiv.innerHTML = escapeHtml(fullResponse);
                if (metrics) {
                    addMetrics(assistantDiv, metrics);
                }

                messages.push({ role: 'assistant', content: fullResponse });

            } catch (error) {
                contentDiv.textContent = 'Error: ' + error.message;
            }

            isStreaming = false;
            document.getElementById('sendBtn').disabled = false;
            input.focus();
        }

        function addMessageToUI(role, content, isStreaming = false) {
            const container = document.getElementById('messages');
            const div = document.createElement('div');
            div.className = 'message ' + role;

            const label = role === 'user' ? 'You' : 'Assistant';
            div.innerHTML = '<div class="message-label">' + label + '</div><div class="message-content">' + escapeHtml(content) + (isStreaming ? '<span class="typing-cursor"></span>' : '') + '</div>';

            container.appendChild(div);
            scrollToBottom();
            return div;
        }

        function addMetrics(div, m) {
            const metricsDiv = document.createElement('div');
            metricsDiv.className = 'metrics';

            const ttftClass = m.ttft < 300 ? '' : m.ttft < 500 ? 'warn' : 'bad';
            const tpsClass = m.tps > 30 ? '' : m.tps > 20 ? 'warn' : 'bad';

            metricsDiv.innerHTML = '<span>Input: <span class="value">' + m.input_tokens + ' tok</span></span><span>TTFT: <span class="value ' + ttftClass + '">' + m.ttft + 'ms</span></span><span>TT-Punct: <span class="value">' + m.ttp + 'ms</span></span><span>TPS: <span class="value ' + tpsClass + '">' + m.tps + '</span></span><span>Output: <span class="value">' + m.tokens + ' tok</span></span>';

            div.appendChild(metricsDiv);
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        function scrollToBottom() {
            const container = document.getElementById('chatContainer');
            container.scrollTop = container.scrollHeight;
        }

        document.getElementById('input').focus();
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_messages = data.get('messages', [])

    # Count tokens in just the latest user message
    latest_msg = user_messages[-1]["content"] if user_messages else ""
    try:
        tok_resp = httpx.post(f"http://localhost:8000/tokenize",
                              json={"model": MODEL, "prompt": latest_msg}, timeout=5.0)
        input_token_count = tok_resp.json().get("count", 0)
    except Exception:
        input_token_count = 0

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + user_messages

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.7,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    def generate():
        start_time = time.perf_counter()
        first_token_time = None
        first_punct_time = None
        token_count = 0
        sentence_enders = {'.', '!', '?', ',', ';', ':'}

        try:
            with httpx.Client(timeout=120.0) as client:
                with client.stream("POST", API_URL, json=payload) as response:
                    response.raise_for_status()

                    for line in response.iter_lines():
                        if not line or line == "data: [DONE]":
                            continue

                        if line.startswith("data: "):
                            line = line[6:]

                        try:
                            data = json.loads(line)

                            choices = data.get("choices", [])
                            delta = choices[0].get("delta", {}) if choices else {}
                            content = delta.get("content", "")

                            if content:
                                now = time.perf_counter()

                                if first_token_time is None:
                                    first_token_time = now

                                if first_punct_time is None:
                                    for char in content:
                                        if char in sentence_enders:
                                            first_punct_time = now
                                            break

                                token_count += 1
                                yield f"data: {json.dumps({'token': content})}\n\n"

                        except json.JSONDecodeError:
                            continue

            end_time = time.perf_counter()
            ttft_ms = int((first_token_time - start_time) * 1000) if first_token_time else 0
            ttp_ms = int((first_punct_time - start_time) * 1000) if first_punct_time else 0

            if first_token_time and token_count > 1:
                gen_time = end_time - first_token_time
                tps = round((token_count - 1) / gen_time, 1) if gen_time > 0 else 0
            else:
                tps = 0

            metrics = {
                "ttft": ttft_ms,
                "ttp": ttp_ms,
                "tps": tps,
                "tokens": token_count,
                "input_tokens": input_token_count
            }
            yield f"data: {json.dumps({'metrics': metrics})}\n\n"
            yield "data: [DONE]\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no'
        }
    )


if __name__ == '__main__':
    print("Starting chat server at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
