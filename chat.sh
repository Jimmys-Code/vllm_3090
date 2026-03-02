#!/usr/bin/env bash
curl -sN http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cyankiwi/Qwen3.5-27B-AWQ-4bit",
    "messages": [{"role": "user", "content": "Write a short story about a robot who discovers music for the first time."}],
    "max_tokens": 500,
    "temperature": 0.7,
    "stream": true,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | while IFS= read -r line; do
    line="${line#data: }"
    [ -z "$line" ] || [ "$line" = "[DONE]" ] && continue
    printf '%s' "$line" | python3 -c "import sys,json; d=json.load(sys.stdin).get('choices',[{}])[0].get('delta',{}).get('content',''); print(d,end='',flush=True)" 2>/dev/null
done
echo
