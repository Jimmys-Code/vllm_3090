#!/usr/bin/env python3
"""
vLLM Concurrency Benchmark
Tests: warmup → single user (3 msgs) → two users simultaneous (3 msgs each)
Targets: <20.5GB VRAM | <300ms TTFT | >30 TPS | 12k ctx | ~7-8k sys prompt
"""

import json
import time
import subprocess
import sys
import os
import threading
from pathlib import Path
from urllib.request import Request, urlopen

API_URL = os.environ.get("API_URL", "http://localhost:8000")
MODEL = "cyankiwi/Qwen3.5-27B-AWQ-4bit"
MAX_TOKENS = 200
TEMPERATURE = 0.7

SCRIPT_DIR = Path(__file__).parent
SYSTEM_PROMPT = (SCRIPT_DIR / "system_prompt.txt").read_text()
RESULTS_DIR = SCRIPT_DIR / "benchmark_results"
RESULTS_DIR.mkdir(exist_ok=True)

# Colors
RED = "\033[0;31m"
GREEN = "\033[0;32m"
YELLOW = "\033[1;33m"
CYAN = "\033[0;36m"
BOLD = "\033[1m"
NC = "\033[0m"

PROMPTS = [
    "What are your office hours?",
    "How much does a heat pump cost?",
    "Do you install on the Atherton Tablelands?",
    "What panels do you sell?",
    "How do I connect my SMA inverter to wifi?",
    "What is the shutdown procedure for my solar system?",
    "Do you offer payment plans?",
    "What is the warranty on the Stiebel Eltron heat pump?",
    "Can you clean my solar panels?",
    "Do you ship to Papua New Guinea?",
]


def get_vram_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.split("\n")[0].strip())
    except Exception:
        return 0


def get_vram_gb():
    return get_vram_mb() / 1024


def send_request(prompt: str, label: str) -> dict:
    """Send a streaming request and measure TTFT, TPS, etc."""
    payload = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    })

    req = Request(
        f"{API_URL}/v1/chat/completions",
        data=payload.encode(),
        headers={"Content-Type": "application/json"},
    )

    t_start = time.monotonic()
    first_token_t = None
    token_count = 0
    status = "FAIL"

    try:
        resp = urlopen(req, timeout=120)
        buf = b""
        while True:
            chunk = resp.read(1)
            if not chunk:
                break
            buf += chunk
            if chunk == b"\n":
                line = buf.decode("utf-8", errors="replace").strip()
                buf = b""
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    content = (
                        obj.get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content", "")
                    )
                    if content:
                        if first_token_t is None:
                            first_token_t = time.monotonic()
                        token_count += 1
                except json.JSONDecodeError:
                    pass

        t_end = time.monotonic()
        if first_token_t is not None:
            status = "OK"
    except Exception as e:
        t_end = time.monotonic()
        print(f"  ERROR ({label}): {e}", file=sys.stderr)

    if status == "OK":
        ttft_ms = int((first_token_t - t_start) * 1000)
        gen_s = t_end - first_token_t
        gen_ms = int(gen_s * 1000)
        total_ms = int((t_end - t_start) * 1000)
        tps = token_count / gen_s if gen_s > 0 else 0
    else:
        ttft_ms = -1
        gen_ms = 0
        total_ms = int((t_end - t_start) * 1000)
        tps = 0

    return {
        "label": label,
        "ttft_ms": ttft_ms,
        "gen_ms": gen_ms,
        "total_ms": total_ms,
        "tokens": token_count,
        "tps": round(tps, 1),
        "status": status,
    }


def send_3_sequential(prefix: str, offset: int = 0) -> list:
    """Send 3 messages back-to-back, return list of results."""
    results = []
    for i in range(3):
        idx = (offset + i) % len(PROMPTS)
        r = send_request(PROMPTS[idx], f"{prefix}_msg{i+1}")
        results.append(r)
    return results


def print_results(results: list):
    print(
        f"\n  {CYAN}{'Label':<12}  {'TTFT':<8}  {'GenTime':<8}  {'Total':<8}  {'Toks':<6}  {'TPS':<8}  {'Status'}{NC}"
    )
    print("  " + "─" * 66)
    for r in results:
        if r["status"] == "OK":
            color = GREEN if r["ttft_ms"] <= 300 else RED
        else:
            color = RED
        print(
            f"  {color}{r['label']:<12}  {r['ttft_ms']}ms{'':<4}  {r['gen_ms']}ms{'':<4}  "
            f"{r['total_ms']}ms{'':<4}  {r['tokens']:<6}  {r['tps']}t/s{'':<3}  {r['status']}{NC}"
        )


def save_results(results: list, filename: str):
    path = RESULTS_DIR / filename
    with open(path, "w") as f:
        for r in results:
            f.write(
                f"{r['label']} {r['ttft_ms']} {r['gen_ms']} {r['total_ms']} "
                f"{r['tokens']} {r['tps']} {r['status']}\n"
            )


def main():
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")
    print(f"{BOLD}  vLLM Benchmark — Single User vs Two Users{NC}")
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")
    print()
    print(f"  Model:           {MODEL}")
    words = len(SYSTEM_PROMPT.split())
    print(f"  System prompt:   ~{int(words * 1.3)} tokens ({words} words)")
    print(f"  Max new tokens:  {MAX_TOKENS}")
    print(f"  Server:          {API_URL}")
    print()
    print(f"{BOLD}Targets:{NC}")
    print(f"  TTFT  < 300 ms")
    print(f"  TPS   > 30 tok/s")
    print(f"  VRAM  < 20.5 GB")
    print()
    print(f"  VRAM now: {BOLD}{get_vram_gb():.2f} GB{NC}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 1: WARMUP — retry until server responds
    # ══════════════════════════════════════════════════════════════
    print(f"\n{BOLD}── Phase 1: Warmup ──{NC}")
    print(f"{YELLOW}  Waiting for server (retrying until response)...{NC}")

    attempt = 0
    max_retries = 10
    while attempt < max_retries:
        attempt += 1
        r = send_request("Hello", "warmup")
        if r["status"] == "OK":
            print(
                f"{GREEN}  Warmup complete on attempt {attempt}. "
                f"TTFT={r['ttft_ms']}ms TPS={r['tps']}{NC}"
            )
            break
        else:
            print(f"  {YELLOW}Attempt {attempt}/{max_retries} failed, retrying...{NC}")
            time.sleep(1)
    else:
        print(f"  {RED}ERROR: No response after {max_retries} attempts{NC}")
        return 1

    print(f"  VRAM after warmup: {BOLD}{get_vram_gb():.2f} GB{NC}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 2: SINGLE USER — 3 messages back-to-back
    # ══════════════════════════════════════════════════════════════
    print(f"\n{BOLD}── Phase 2: Single User (3 messages back-to-back) ──{NC}")

    single_results = send_3_sequential("solo", 0)
    print_results(single_results)
    save_results(single_results, "single_user.txt")

    print(f"\n  VRAM: {BOLD}{get_vram_gb():.2f} GB{NC}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 3: TWO USERS — 3 messages each, simultaneously
    # ══════════════════════════════════════════════════════════════
    print(f"\n{BOLD}── Phase 3: Two Users Simultaneous (3 messages each) ──{NC}")
    print(f"  {YELLOW}Both users sending 3 back-to-back messages at the same time{NC}")

    dual_results_a = []
    dual_results_b = []

    def user_a():
        dual_results_a.extend(send_3_sequential("UserA", 0))

    def user_b():
        dual_results_b.extend(send_3_sequential("UserB", 5))

    ta = threading.Thread(target=user_a)
    tb = threading.Thread(target=user_b)
    ta.start()
    tb.start()
    ta.join()
    tb.join()

    dual_results = sorted(dual_results_a + dual_results_b, key=lambda r: r["label"])
    print_results(dual_results)
    save_results(dual_results, "dual_user.txt")

    print(f"\n  VRAM: {BOLD}{get_vram_gb():.2f} GB{NC}")

    # ══════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════
    print(f"\n{BOLD}═══════════════════════════════════════════════════════{NC}")
    print(f"{BOLD}  VERDICT{NC}")
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")

    vram_mb = get_vram_mb()
    vram_gb = get_vram_gb()

    # Analyze
    s_ok = [r for r in single_results if r["status"] == "OK"]
    d_ok = [r for r in dual_results if r["status"] == "OK"]

    s_ttft_max = max((r["ttft_ms"] for r in s_ok), default=0)
    s_tps_min = min((r["tps"] for r in s_ok), default=0)
    d_ttft_max = max((r["ttft_ms"] for r in d_ok), default=0)
    d_tps_min = min((r["tps"] for r in d_ok), default=0)

    print()
    print(
        f"  {BOLD}{'':20}  {'Single User':14}  {'Two Users':14}  {'Target':10}{NC}"
    )
    print("  " + "─" * 62)

    s_ttft_c = GREEN if s_ttft_max <= 300 else RED
    d_ttft_c = GREEN if d_ttft_max <= 300 else RED
    print(
        f"  {'TTFT (worst)':20}  {s_ttft_c}{s_ttft_max}ms{'':<10}{NC}  "
        f"{d_ttft_c}{d_ttft_max}ms{'':<10}{NC}  <300ms"
    )

    s_tps_c = GREEN if s_tps_min >= 30 else RED
    d_tps_c = GREEN if d_tps_min >= 30 else RED
    print(
        f"  {'TPS (worst)':20}  {s_tps_c}{s_tps_min} tok/s{'':<6}{NC}  "
        f"{d_tps_c}{d_tps_min} tok/s{'':<6}{NC}  >30 tok/s"
    )

    vram_c = GREEN if vram_mb <= 20992 else RED
    print(
        f"  {'VRAM':20}  {vram_c}{vram_gb:.2f} GB{'':<7}{NC}  "
        f"{vram_c}{vram_gb:.2f} GB{'':<7}{NC}  <20.5 GB"
    )

    print()
    all_pass = (
        s_ttft_max <= 300
        and d_ttft_max <= 300
        and s_tps_min >= 30
        and d_tps_min >= 30
        and vram_mb <= 20992
    )

    if all_pass:
        print(f"  {GREEN}{BOLD}ALL TARGETS MET{NC}")
    else:
        print(f"  {RED}{BOLD}TARGETS NOT MET{NC}")
        if d_ttft_max > s_ttft_max:
            print(
                f"  {YELLOW}Concurrency hiccup: two-user TTFT {d_ttft_max}ms "
                f"vs single {s_ttft_max}ms (+{d_ttft_max - s_ttft_max}ms){NC}"
            )
        if d_tps_min < s_tps_min:
            print(
                f"  {YELLOW}Concurrency slowdown: two-user TPS {d_tps_min} "
                f"vs single {s_tps_min} (-{s_tps_min - d_tps_min} tok/s){NC}"
            )

    print(f"\n  Results: {RESULTS_DIR}/")
    print()

    # Return pass/fail for scripting
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
