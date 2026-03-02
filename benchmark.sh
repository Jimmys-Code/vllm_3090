#!/usr/bin/env bash
set -euo pipefail

MODEL="cyankiwi/Qwen3.5-27B-AWQ-4bit"
API="http://localhost:8000/v1/chat/completions"

echo "============================================================"
echo "  vLLM Benchmark: Qwen3.5-27B-AWQ-4bit on RTX 3090"
echo "  $(date)"
echo "============================================================"
echo ""

# --- Goal check ---
echo "=== INITIAL GOALS ==="
echo "  1. Context size: 14k tokens     (non-negotiable)"
echo "  2. Concurrent users: 2-3"
echo "  3. VRAM usage: < 20 GiB"
echo "  4. Speed: as fast as possible"
echo ""

# --- VRAM baseline ---
echo "=== VRAM BASELINE (idle) ==="
nvidia-smi --query-gpu=memory.used,memory.total,memory.free --format=csv
echo ""

# --- Helper: send one request, measure TTFT and total time, extract tokens ---
send_request() {
    local id=$1
    local prompt=$2
    local max_tokens=$3
    local tmpfile=$(mktemp)

    local start_time=$(date +%s%3N)

    # Use curl with write-out to get time_starttransfer (≈ TTFT)
    local http_code
    http_code=$(curl -s -o "$tmpfile" -w "%{time_starttransfer}|%{time_total}" \
        -X POST "$API" \
        -H "Content-Type: application/json" \
        -d "{
            \"model\": \"$MODEL\",
            \"messages\": [{\"role\": \"user\", \"content\": \"$prompt\"}],
            \"max_tokens\": $max_tokens,
            \"temperature\": 0.7
        }" 2>&1)

    local ttft=$(echo "$http_code" | cut -d'|' -f1)
    local total=$(echo "$http_code" | cut -d'|' -f2)

    # Extract completion tokens from response
    local completion_tokens=$(python3 -c "
import json, sys
try:
    data = json.load(open('$tmpfile'))
    print(data.get('usage', {}).get('completion_tokens', 0))
except:
    print(0)
" 2>/dev/null)

    local prompt_tokens=$(python3 -c "
import json, sys
try:
    data = json.load(open('$tmpfile'))
    print(data.get('usage', {}).get('prompt_tokens', 0))
except:
    print(0)
" 2>/dev/null)

    # Check for errors
    local error=$(python3 -c "
import json
try:
    data = json.load(open('$tmpfile'))
    if 'error' in data:
        print(data['error'].get('message', 'unknown error')[:80])
    else:
        print('ok')
except:
    print('parse_error')
" 2>/dev/null)

    # Calculate tokens/sec
    local tps="N/A"
    if [ "$completion_tokens" -gt 0 ] 2>/dev/null; then
        tps=$(python3 -c "print(f'{$completion_tokens / $total:.1f}')" 2>/dev/null || echo "N/A")
    fi

    rm -f "$tmpfile"
    echo "  req[$id]  TTFT=${ttft}s  Total=${total}s  Tokens=${completion_tokens}  Prompt=${prompt_tokens}  TPS=${tps}  Status=${error}"
}

# ============================================================
# TEST 1: Single request warmup
# ============================================================
echo "=== TEST 1: Single Request (warmup) ==="
send_request 0 "Write a short haiku about computers." 100
echo ""

echo "=== VRAM AFTER WARMUP ==="
nvidia-smi --query-gpu=memory.used,memory.total,memory.free --format=csv
echo ""

# ============================================================
# TEST 2: Sequential requests (back-to-back, 5 requests)
# ============================================================
echo "=== TEST 2: 5 Sequential Requests ==="
seq_start=$(date +%s%3N)
for i in $(seq 1 5); do
    send_request $i "Explain the concept of recursion in programming in exactly 3 sentences." 200
done
seq_end=$(date +%s%3N)
seq_elapsed=$(( seq_end - seq_start ))
echo "  Total sequential time: ${seq_elapsed}ms ($(python3 -c "print(f'{$seq_elapsed/1000:.1f}')")s)"
echo ""

echo "=== VRAM AFTER SEQUENTIAL ==="
nvidia-smi --query-gpu=memory.used,memory.total,memory.free --format=csv
echo ""

# ============================================================
# TEST 3: Concurrent requests (5 at once)
# ============================================================
echo "=== TEST 3: 5 Concurrent Requests ==="
conc_start=$(date +%s%3N)

for i in $(seq 1 5); do
    send_request $i "Write a brief explanation of how neural networks learn, in 3 sentences." 200 &
done
wait

conc_end=$(date +%s%3N)
conc_elapsed=$(( conc_end - conc_start ))
echo "  Total concurrent time: ${conc_elapsed}ms ($(python3 -c "print(f'{$conc_elapsed/1000:.1f}')")s)"
echo ""

echo "=== VRAM DURING/AFTER CONCURRENT ==="
nvidia-smi --query-gpu=memory.used,memory.total,memory.free --format=csv
echo ""

# ============================================================
# TEST 4: Concurrent with 3 requests (target concurrency)
# ============================================================
echo "=== TEST 4: 3 Concurrent Requests (target concurrency) ==="
conc3_start=$(date +%s%3N)

for i in $(seq 1 3); do
    send_request $i "What are the three laws of thermodynamics? Explain each in one sentence." 200 &
done
wait

conc3_end=$(date +%s%3N)
conc3_elapsed=$(( conc3_end - conc3_start ))
echo "  Total concurrent time (3 req): ${conc3_elapsed}ms ($(python3 -c "print(f'{$conc3_elapsed/1000:.1f}')")s)"
echo ""

# ============================================================
# SUMMARY
# ============================================================
echo "============================================================"
echo "  GOAL ASSESSMENT"
echo "============================================================"
vram_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
vram_gib=$(python3 -c "print(f'{$vram_used / 1024:.2f}')")
echo ""
echo "  1. Context size 14k:     CONFIGURED (max_model_len=14336)"
echo "  2. Concurrency 2-3:      CONFIGURED (max_num_seqs=3, reported 4.31x @ 14k)"
echo "  3. VRAM < 20 GiB:        CURRENT = ${vram_gib} GiB (${vram_used} MiB)"
if [ "$vram_used" -le 20480 ]; then
    echo "                           ✓ PASS - Under 20 GiB"
else
    echo "                           ✗ FAIL - Over 20 GiB (model=17.65 GiB + KV cache + overhead)"
    echo "                           NOTE: Model weights alone = 17.65 GiB. Under 20 GiB requires"
    echo "                           cpu-offload-gb which trades latency for VRAM savings."
fi
echo "  4. Speed:                See TPS and TTFT results above"
echo ""
echo "============================================================"
echo "  Benchmark complete at $(date)"
echo "============================================================"
