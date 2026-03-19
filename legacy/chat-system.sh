#!/usr/bin/env bash
SYSTEM_PROMPT=$(cat "$(dirname "$0")/system_prompt.txt")
USER_MSG="${1:-Hello} Write a short story and explain everything that you know."

PAYLOAD=$(python3 -c "
import json, sys
print(json.dumps({
    'model': 'cyankiwi/Qwen3.5-27B-AWQ-4bit',
    'messages': [
        {'role': 'system', 'content': sys.argv[1]},
        {'role': 'user', 'content': sys.argv[2]}
    ],
    'max_tokens': 500,
    'temperature': 0.7,
    'stream': True,
    'chat_template_kwargs': {'enable_thinking': False}
}))
" "$SYSTEM_PROMPT" "$USER_MSG")

curl -sN http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD" | while IFS= read -r line; do
    line="${line#data: }"
    [ -z "$line" ] || [ "$line" = "[DONE]" ] && continue
    printf '%s' "$line" | python3 -c "import sys,json; d=json.load(sys.stdin).get('choices',[{}])[0].get('delta',{}).get('content',''); print(d,end='',flush=True)" 2>/dev/null
done
echo
