#!/usr/bin/env bash
# =============================================================================
# vLLM Concurrency Benchmark (uses system prompt like chat-system.sh)
# Targets: <20.5GB VRAM | <300ms TTFT | 12k context | ~7-8k system prompt
# =============================================================================

set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"
MODEL="cyankiwi/Qwen3.5-27B-AWQ-4bit"
SYSTEM_PROMPT=$(cat "$(dirname "$0")/system_prompt.txt")
MAX_TOKENS=200
TEMPERATURE=0.7
RESULTS_DIR="$(dirname "$0")/benchmark_results"
mkdir -p "$RESULTS_DIR"

# Colors
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

# Prompts that a real user would ask this business
PROMPTS=(
  "What are your office hours?"
  "How much does a heat pump cost?"
  "Do you install on the Atherton Tablelands?"
  "What panels do you sell?"
  "How do I connect my SMA inverter to wifi?"
  "What is the shutdown procedure for my solar system?"
  "Do you offer payment plans?"
  "What is the warranty on the Stiebel Eltron heat pump?"
  "Can you clean my solar panels?"
  "Do you ship to Papua New Guinea?"
  "What inverters do you sell?"
  "How loud is the Fronius inverter?"
  "What is your address?"
  "Do you do commercial installs?"
  "How much is a 6.6kW system?"
  "What happens to my solar if I lose power?"
)

# ---- Helpers ----------------------------------------------------------------

get_vram_mb() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | head -1 | tr -d ' ' || echo "0"
}

get_vram_gb() {
  local mb; mb=$(get_vram_mb)
  awk "BEGIN {printf \"%.2f\", $mb / 1024}"
}

check_server() {
  if ! curl -sf "$API_URL/health" >/dev/null 2>&1; then
    echo -e "${RED}ERROR: vLLM server not reachable at $API_URL${NC}"
    exit 1
  fi
}

est_sys_tokens() {
  local words; words=$(echo "$SYSTEM_PROMPT" | wc -w)
  awk "BEGIN {printf \"%d\", $words * 1.3}"
}

# ---- Single streaming request → outputs one line of metrics -----------------
# Writes: REQ_ID TTFT_MS TOTAL_MS TOKEN_COUNT STATUS
single_request() {
  local prompt="$1"
  local req_id="$2"

  local payload
  payload=$(python3 -c "
import json, sys
print(json.dumps({
    'model': sys.argv[1],
    'messages': [
        {'role': 'system', 'content': sys.argv[2]},
        {'role': 'user', 'content': sys.argv[3]}
    ],
    'max_tokens': $MAX_TOKENS,
    'temperature': $TEMPERATURE,
    'stream': True,
    'chat_template_kwargs': {'enable_thinking': False}
}))
" "$MODEL" "$SYSTEM_PROMPT" "$prompt")

  # Use python for accurate timing — bash date +%N has ms-level jitter
  python3 -c "
import sys, json, time, urllib.request

url = sys.argv[1] + '/v1/chat/completions'
data = sys.argv[2].encode()

req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
req_id = sys.argv[3]

t_start = time.monotonic()
first_token_t = None
token_count = 0

try:
    resp = urllib.request.urlopen(req, timeout=120)
    for raw in resp:
        line = raw.decode('utf-8', errors='replace').strip()
        if not line.startswith('data: '):
            continue
        chunk = line[6:]
        if chunk == '[DONE]':
            break
        try:
            obj = json.loads(chunk)
            content = obj.get('choices', [{}])[0].get('delta', {}).get('content', '')
            if content:
                if first_token_t is None:
                    first_token_t = time.monotonic()
                token_count += 1
        except json.JSONDecodeError:
            pass

    t_end = time.monotonic()
    if first_token_t is not None:
        ttft_ms = int((first_token_t - t_start) * 1000)
        total_ms = int((t_end - t_start) * 1000)
        print(f'{req_id} {ttft_ms} {total_ms} {token_count} OK')
    else:
        total_ms = int((t_end - t_start) * 1000)
        print(f'{req_id} -1 {total_ms} 0 FAIL')
except Exception as e:
    t_end = time.monotonic()
    total_ms = int((t_end - t_start) * 1000)
    print(f'{req_id} -1 {total_ms} 0 ERR:{str(e)[:40]}', file=sys.stderr)
    print(f'{req_id} -1 {total_ms} 0 FAIL')
" "$API_URL" "$payload" "$req_id"
}

# ---- Run one concurrency level ----------------------------------------------

run_concurrency_test() {
  local concurrency=$1
  local run_file="$RESULTS_DIR/run_c${concurrency}.txt"
  > "$run_file"

  echo -e "\n${CYAN}━━━ Concurrency: $concurrency ━━━${NC}"
  echo -e "  VRAM before: $(get_vram_gb) GB"

  local pids=()
  local wall_start
  wall_start=$(date +%s%N)

  for i in $(seq 1 "$concurrency"); do
    local idx=$(( (i - 1) % ${#PROMPTS[@]} ))
    single_request "${PROMPTS[$idx]}" "$i" >> "$run_file" &
    pids+=($!)
  done

  for pid in "${pids[@]}"; do
    wait "$pid" 2>/dev/null || true
  done

  local wall_end
  wall_end=$(date +%s%N)
  local wall_ms=$(( (wall_end - wall_start) / 1000000 ))

  # Parse results
  local ok=0 fail=0 ttft_sum=0 ttft_max=0 ttft_min=999999 total_tokens=0
  while read -r req_id ttft total tokens status; do
    if [[ "$status" == "OK" ]]; then
      ok=$((ok + 1))
      ttft_sum=$((ttft_sum + ttft))
      total_tokens=$((total_tokens + tokens))
      (( ttft > ttft_max )) && ttft_max=$ttft
      (( ttft < ttft_min )) && ttft_min=$ttft
    else
      fail=$((fail + 1))
    fi
  done < "$run_file"

  local vram_now; vram_now=$(get_vram_gb)
  local vram_mb; vram_mb=$(get_vram_mb)
  local ttft_avg=0
  (( ok > 0 )) && ttft_avg=$((ttft_sum / ok))

  # Pass/fail indicators
  local pf_ttft pf_vram
  if (( ok == 0 )); then
    pf_ttft="${RED}NO DATA${NC}"
  elif (( ttft_max <= 300 )); then
    pf_ttft="${GREEN}PASS${NC}"
  else
    pf_ttft="${RED}FAIL${NC}"
  fi

  if (( vram_mb <= 20992 )); then
    pf_vram="${GREEN}PASS${NC}"
  else
    pf_vram="${RED}FAIL${NC}"
  fi

  printf "  %-18s %s\n" "Requests:" "$ok OK / $fail FAIL"
  printf "  %-18s %s ms\n" "TTFT avg:" "$ttft_avg"
  printf "  %-18s %s ms\n" "TTFT min:" "$ttft_min"
  printf "  %-18s %s ms\n" "TTFT max:" "$ttft_max"
  printf "  %-18s %s ms\n" "Wall time:" "$wall_ms"
  printf "  %-18s %s\n" "Tokens generated:" "$total_tokens"
  printf "  %-18s %s GB\n" "VRAM:" "$vram_now"
  echo -e "  TTFT < 300ms:    $pf_ttft (worst: ${ttft_max}ms)"
  echo -e "  VRAM < 20.5GB:   $pf_vram (${vram_now} GB)"

  echo "$concurrency $ok $fail $ttft_avg $ttft_min $ttft_max $wall_ms $vram_now" >> "$RESULTS_DIR/summary.txt"
}

# ---- VRAM sampler (background) ----------------------------------------------

vram_sampler() {
  local logfile="$RESULTS_DIR/vram_log.csv"
  echo "ts_ms,vram_mb" > "$logfile"
  while true; do
    echo "$(date +%s%3N),$(get_vram_mb)" >> "$logfile"
    sleep 0.5
  done
}

# ---- Main -------------------------------------------------------------------

main() {
  local levels=(1 2 4 8 12 16)

  echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
  echo -e "${BOLD}  vLLM Concurrency Benchmark${NC}"
  echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
  echo ""
  echo "  Model:           $MODEL"
  echo "  System prompt:   ~$(est_sys_tokens) tokens ($(echo "$SYSTEM_PROMPT" | wc -c) bytes)"
  echo "  Max new tokens:  $MAX_TOKENS"
  echo "  Context target:  12k"
  echo "  Server:          $API_URL"
  echo ""
  echo -e "${BOLD}Targets:${NC}"
  echo "  TTFT  < 300 ms"
  echo "  VRAM  < 20.5 GB"
  echo ""

  check_server
  echo -e "${GREEN}Server reachable.${NC}"

  # Allow overriding levels: ./benchmark.sh 1 2 4
  if [[ $# -gt 0 ]]; then
    levels=("$@")
  fi

  # Background VRAM sampler
  vram_sampler &
  local sampler_pid=$!
  trap "kill $sampler_pid 2>/dev/null; exit" EXIT INT TERM

  > "$RESULTS_DIR/summary.txt"

  echo -e "\nInitial VRAM: ${BOLD}$(get_vram_gb) GB${NC}"
  echo -e "\n${BOLD}Running benchmarks...${NC}"

  # Warmup: single request so model/KV cache is primed
  echo -e "\n${YELLOW}Warmup request...${NC}"
  single_request "Hello, what do you do?" 0 > /dev/null
  echo -e "${GREEN}Warmup done.${NC}"

  for c in "${levels[@]}"; do
    run_concurrency_test "$c"
    sleep 2
  done

  kill "$sampler_pid" 2>/dev/null || true

  # ---- Summary Table --------------------------------------------------------
  echo -e "\n${BOLD}═══════════════════════════════════════════════════════════════════${NC}"
  echo -e "${BOLD}  SUMMARY${NC}"
  echo -e "${BOLD}═══════════════════════════════════════════════════════════════════${NC}"
  printf "\n  ${BOLD}%-6s  %-5s  %-5s  %-9s  %-9s  %-9s  %-10s  %-7s${NC}\n" \
    "Conc" "OK" "FAIL" "TTFT min" "TTFT max" "TTFT avg" "Wall(ms)" "VRAM"
  echo "  ────────────────────────────────────────────────────────────────"

  while read -r conc ok fail avg mn mx wall vram; do
    local color="$GREEN"
    (( mx > 300 )) && color="$RED"
    printf "  %-6s  %-5s  %-5s  ${color}%-9s  %-9s  %-9s${NC}  %-10s  %-7s\n" \
      "$conc" "$ok" "$fail" "${mn}ms" "${mx}ms" "${avg}ms" "$wall" "${vram}GB"
  done < "$RESULTS_DIR/summary.txt"

  # Peak VRAM
  local peak_vram
  peak_vram=$(tail -n +2 "$RESULTS_DIR/vram_log.csv" | cut -d, -f2 | sort -n | tail -1 2>/dev/null || echo "0")
  local peak_gb
  peak_gb=$(awk "BEGIN {printf \"%.2f\", $peak_vram / 1024}")

  echo ""
  echo -e "  Peak VRAM: ${BOLD}${peak_gb} GB${NC} (${peak_vram} MB)"
  if (( peak_vram <= 20992 )); then
    echo -e "  VRAM target:  ${GREEN}PASS${NC}"
  else
    echo -e "  VRAM target:  ${RED}FAIL (> 20.5 GB)${NC}"
  fi

  # Find max passing concurrency
  local max_pass=0
  while read -r conc ok fail avg mn mx wall vram; do
    (( mx <= 300 && ok > 0 )) && max_pass=$conc
  done < "$RESULTS_DIR/summary.txt"

  echo ""
  if (( max_pass > 0 )); then
    echo -e "  ${GREEN}Max concurrency with TTFT < 300ms: ${BOLD}$max_pass${NC}"
  else
    echo -e "  ${RED}No concurrency level met the 300ms TTFT target.${NC}"
  fi

  echo -e "\n  Results: $RESULTS_DIR/"
  echo ""
}

main "$@"
