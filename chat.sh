#!/usr/bin/env bash
curl -sN --max-time 90 http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cyankiwi/Qwen3.5-27B-AWQ-4bit",
    "messages": [{"role": "user", "content": "Write a short story about a robot who discovers music for the first time."}],
    "max_tokens": 500,
    "temperature": 0.7,
    "stream": true,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | python3 -u -c "
import sys, json
for line in sys.stdin:
    line = line.strip()
    if line.startswith('data: '):
        line = line[6:]
    if not line or line == '[DONE]':
        continue
    try:
        delta = json.loads(line).get('choices', [{}])[0].get('delta', {}).get('content', '')
        if delta:
            print(delta, end='', flush=True)
    except json.JSONDecodeError:
        pass
print()
"
