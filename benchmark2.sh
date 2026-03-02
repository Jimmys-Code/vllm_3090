#!/usr/bin/env bash
set -euo pipefail

MODEL="cyankiwi/Qwen3.5-27B-AWQ-4bit"
API="http://localhost:8000/v1/chat/completions"

echo "============================================================"
echo "  vLLM Benchmark (No Thinking) - Qwen3.5-27B-AWQ-4bit"
echo "  $(date)"
echo "============================================================"
echo ""
echo "  Targets: TTFT < 300ms, TPS > 40 tok/s"
echo ""

# --- VRAM baseline ---
echo "=== VRAM BASELINE ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo ""

# Streaming request that measures real TTFT and generation TPS
send_streaming_request() {
    local id=$1
    local prompt=$2
    local max_tokens=$3

    python3 -c "
import time, json, urllib.request, sys

url = '$API'
data = json.dumps({
    'model': '$MODEL',
    'messages': [{'role': 'user', 'content': '''$prompt'''}],
    'max_tokens': $max_tokens,
    'temperature': 0.7,
    'stream': True,
    'chat_template_kwargs': {'enable_thinking': False}
}).encode()

req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})

start = time.perf_counter()
first_token_time = None
token_count = 0
content = ''

try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        buf = b''
        while True:
            chunk = resp.read(1)
            if not chunk:
                break
            buf += chunk
            # Process complete SSE lines
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                line = line.decode('utf-8', errors='replace').strip()
                if not line.startswith('data: '):
                    continue
                payload = line[6:]
                if payload == '[DONE]':
                    break
                try:
                    obj = json.loads(payload)
                    delta = obj.get('choices', [{}])[0].get('delta', {})
                    c = delta.get('content', '')
                    if c:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        token_count += 1
                        content += c
                except json.JSONDecodeError:
                    pass
except Exception as e:
    print(f'  req[$id]  ERROR: {e}', file=sys.stderr)
    sys.exit(1)

end = time.perf_counter()
total = end - start

if first_token_time is not None:
    ttft_ms = (first_token_time - start) * 1000
    gen_time = end - first_token_time
    tps = token_count / gen_time if gen_time > 0 else 0
    print(f'  req[$id]  TTFT={ttft_ms:.0f}ms  GenTime={gen_time:.2f}s  Tokens={token_count}  TPS={tps:.1f}  Total={total:.2f}s')
else:
    print(f'  req[$id]  NO TOKENS RECEIVED  Total={total:.2f}s')
" 2>&1
}

# ============================================================
# WARMUP (excluded from results)
# ============================================================
echo "=== WARMUP (excluded) ==="
send_streaming_request W "Hi" 20
echo ""

# ============================================================
# TEST 1: Single requests (5 sequential)
# ============================================================
echo "=== TEST 1: 5 Sequential Requests ==="
seq_start=$(date +%s%3N)
for i in $(seq 1 5); do
    send_streaming_request $i "List 5 interesting facts about the ocean." 200
done
seq_end=$(date +%s%3N)
echo "  Total sequential: $(( seq_end - seq_start ))ms"
echo ""

# ============================================================
# TEST 2: 3 Concurrent requests (target concurrency)
# ============================================================
echo "=== TEST 2: 3 Concurrent Requests ==="
conc_start=$(date +%s%3N)
for i in $(seq 1 3); do
    send_streaming_request $i "Explain how a CPU cache works in 3 sentences." 150 &
done
wait
conc_end=$(date +%s%3N)
echo "  Total concurrent (3): $(( conc_end - conc_start ))ms"
echo ""

# ============================================================
# TEST 3: 5 Concurrent requests (over max-num-seqs=3)
# ============================================================
echo "=== TEST 3: 5 Concurrent Requests ==="
conc5_start=$(date +%s%3N)
for i in $(seq 1 5); do
    send_streaming_request $i "What is photosynthesis? Answer in 2 sentences." 100 &
done
wait
conc5_end=$(date +%s%3N)
echo "  Total concurrent (5): $(( conc5_end - conc5_start ))ms"
echo ""

# ============================================================
# VRAM at end
# ============================================================
echo "=== VRAM AFTER ALL TESTS ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo ""

echo "============================================================"
echo "  Done at $(date)"
echo "============================================================"
