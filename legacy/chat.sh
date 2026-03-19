#!/usr/bin/env bash
MAX_RETRIES=10

for attempt in $(seq 1 $MAX_RETRIES); do
  output=$(curl -sN --max-time 90 http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "cyankiwi/Qwen3.5-27B-AWQ-4bit",
      "messages": [{"role": "user", "content": "Write a short story about a robot who discovers music for the first time."}],
      "max_tokens": 500,
      "temperature": 0.7,
      "stream": true,
      "chat_template_kwargs": {"enable_thinking": false}
    }' 2>/dev/null | while IFS= read -r line; do
      line="${line#data: }"
      [ -z "$line" ] || [ "$line" = "[DONE]" ] && continue
      printf '%s' "$line" | python3 -c "import sys,json; d=json.load(sys.stdin).get('choices',[{}])[0].get('delta',{}).get('content',''); print(d,end='',flush=True)" 2>/dev/null
    done)

  if [ -n "$output" ]; then
    echo "$output"
    exit 0
  fi

  echo "Attempt $attempt/$MAX_RETRIES failed, retrying in 1s..." >&2
  sleep 1
done

echo "ERROR: No response after $MAX_RETRIES attempts" >&2
exit 1
