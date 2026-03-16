#!/bin/bash
# Test LMCache KV cache persistence
# Uses real-sized expert prompts (~32KB each, ~8k tokens) loaded from files
#
# Flow:
#   Round 1: Cold requests (first time each expert - no cache)
#   Round 2: Same requests (should hit cache - faster TTFT)
#   Round 3: Same experts, different user message (prefix still cached)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="cyankiwi/Qwen3.5-27B-AWQ-4bit"
URL="http://localhost:8000/v1/chat/completions"

# Load expert prompts from files
EXPERT_A=$(cat "$SCRIPT_DIR/expert_a_solar.txt")
EXPERT_B=$(cat "$SCRIPT_DIR/expert_b_plumbing.txt")
EXPERT_C=$(cat "$SCRIPT_DIR/expert_c_electrical.txt")

# Check server is up
STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health 2>/dev/null)
if [ "$STATUS" != "200" ]; then
    echo "ERROR: vLLM server not running on port 8000"
    exit 1
fi

send_request() {
    local label="$1"
    local system_prompt="$2"
    local user_msg="$3"

    # Build JSON payload safely with python
    local payload=$(python3 -c "
import json, sys
prompt = sys.stdin.read()
print(json.dumps({
    'model': '$MODEL',
    'messages': [
        {'role': 'system', 'content': prompt},
        {'role': 'user', 'content': '$user_msg'}
    ],
    'max_tokens': 1,
    'temperature': 0,
    'stream': False,
    'chat_template_kwargs': {'enable_thinking': False}
}))
" <<< "$system_prompt")

    local start_ns=$(date +%s%N)
    local response=$(curl -s --max-time 120 "$URL" \
        -H "Content-Type: application/json" \
        -d "$payload")
    local end_ns=$(date +%s%N)
    local elapsed_ms=$(( (end_ns - start_ns) / 1000000 ))

    local prompt_tokens=$(echo "$response" | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['usage']['prompt_tokens'])" 2>/dev/null || echo "?")

    printf "  %-35s %6d ms  (%s prompt tokens)\n" "$label" "$elapsed_ms" "$prompt_tokens"
}

echo "============================================"
echo "  LMCache KV Cache Persistence Test"
echo "  Using real-sized expert prompts (~32KB each)"
echo "============================================"
echo ""

# Check if cache dir has files already
CACHE_COUNT=$(find ~/kv_cache_store/ -type f 2>/dev/null | wc -l)
echo "Cache files before test: $CACHE_COUNT"
echo ""

echo "--- Round 1: Cold requests (first time each expert) ---"
send_request "Expert A (NQ Solar) - COLD"       "$EXPERT_A" "hi"
send_request "Expert B (FNQ Plumbing) - COLD"    "$EXPERT_B" "hi"
send_request "Expert C (Tropical Elec) - COLD"   "$EXPERT_C" "hi"

echo ""
echo "--- Round 2: Warm requests (should hit cache) ---"
send_request "Expert A (NQ Solar) - CACHED"      "$EXPERT_A" "hi"
send_request "Expert B (FNQ Plumbing) - CACHED"   "$EXPERT_B" "hi"
send_request "Expert C (Tropical Elec) - CACHED"  "$EXPERT_C" "hi"

echo ""
echo "--- Round 3: Same experts, different user message ---"
send_request "Expert A (NQ Solar) - diff msg"     "$EXPERT_A" "what are your hours?"
send_request "Expert B (FNQ Plumbing) - diff msg"  "$EXPERT_B" "what are your hours?"
send_request "Expert C (Tropical Elec) - diff msg" "$EXPERT_C" "what are your hours?"

echo ""
CACHE_COUNT_AFTER=$(find ~/kv_cache_store/ -type f 2>/dev/null | wc -l)
echo "Cache files after test: $CACHE_COUNT_AFTER"

if [ "$CACHE_COUNT_AFTER" -gt "$CACHE_COUNT" ]; then
    echo "New cache files created on disk!"
    echo ""
    echo "Disk cache contents:"
    ls -lh ~/kv_cache_store/ | head -20
else
    echo "WARNING: No new cache files found. LMCache may not be writing to disk."
    echo "Check: docker logs vllm-bench 2>&1 | grep -i lmcache"
fi

echo ""
echo "============================================"
echo "  Expected behavior:"
echo "  - COLD requests: higher TTFT (computing KV from scratch)"
echo "  - CACHED requests: lower TTFT (loaded from disk/memory)"
echo "  - Round 3: prefix cached, only new user msg computed"
echo "============================================"
