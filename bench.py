#!/usr/bin/env python3
"""
vLLM Concurrency Benchmark
Tests: warmup → single user (3 msgs) → two phone agents simultaneous (3 msgs each)
     → mixed workload (2 phone agents + 2 helper agents simultaneous)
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

# Small system prompt for helper/background agents (~1k tokens)
HELPER_SYSTEM_PROMPT = """You are a concise classification assistant for a solar energy company's phone system. Your job is to analyze short text snippets and respond with structured JSON answers. Keep responses minimal and precise.

Rules:
- Always respond in valid JSON format
- Be deterministic — same input should give same output
- Do not explain your reasoning unless asked
- Process requests as fast as possible

You handle these classification tasks:
1. Filler word detection: Given a transcript snippet, identify if it contains only filler words (um, uh, like, you know, so, well, I mean, basically, actually, right, okay, hmm, ah, er)
2. Intent classification: Given a customer message, classify intent as one of: greeting, question, complaint, scheduling, pricing, technical_support, farewell, other
3. Sentiment analysis: Given text, classify as: positive, negative, neutral
4. Yes/No extraction: Given a customer response, determine if they said yes or no
5. Language detection: Given text, identify the language
6. Urgency scoring: Given a message, rate urgency 1-5 (1=not urgent, 5=emergency)
7. Topic tagging: Given text, return relevant tags from: solar, battery, inverter, hot_water, installation, maintenance, billing, warranty, general"""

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

# Short prompts for helper/background agents
HELPER_PROMPTS = [
    'Is this a filler word? "um yeah so like basically". Respond JSON: {"filler_only": true/false}',
    'Classify intent: "How much would a 10kW system cost me?". Respond JSON: {"intent": "..."}',
    'Sentiment: "I\'ve been waiting three weeks and nobody called back". Respond JSON: {"sentiment": "..."}',
    'Did the customer say yes or no? "Yeah that sounds good to me". Respond JSON: {"answer": "..."}',
    'Urgency 1-5: "My inverter is making a burning smell". Respond JSON: {"urgency": N}',
    'Tags: "My battery isn\'t charging overnight". Respond JSON: {"tags": [...]}',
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


def get_vllm_vram_mb():
    """Get VRAM used by vLLM process only (excludes desktop/other processes)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        total = 0
        for line in out.split("\n"):
            if line.strip():
                parts = line.split(",")
                if len(parts) >= 2:
                    total += int(parts[1].strip())
        return total
    except Exception:
        return 0


def send_request(prompt: str, label: str, system_prompt: str = None, max_tokens: int = None) -> dict:
    """Send a streaming request and measure TTFT, TPS, etc."""
    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT
    if max_tokens is None:
        max_tokens = MAX_TOKENS
    payload = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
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
    """Send 3 messages back-to-back (phone agent, full system prompt)."""
    results = []
    for i in range(3):
        idx = (offset + i) % len(PROMPTS)
        r = send_request(PROMPTS[idx], f"{prefix}_msg{i+1}")
        results.append(r)
    return results


def send_3_helper(prefix: str, offset: int = 0) -> list:
    """Send 3 messages back-to-back (helper agent, small system prompt, short responses)."""
    results = []
    for i in range(3):
        idx = (offset + i) % len(HELPER_PROMPTS)
        r = send_request(HELPER_PROMPTS[idx], f"{prefix}_msg{i+1}",
                         system_prompt=HELPER_SYSTEM_PROMPT, max_tokens=80)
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
    # PHASE 4: MIXED — 2 phone agents + 2 helper agents simultaneous
    # ══════════════════════════════════════════════════════════════
    print(f"\n{BOLD}── Phase 4: Mixed Workload (2 Phone + 2 Helper agents) ──{NC}")
    print(f"  {YELLOW}Phone agents: 7k system prompt, full responses{NC}")
    print(f"  {YELLOW}Helper agents: ~1k system prompt, short JSON responses{NC}")

    mixed_phone_a = []
    mixed_phone_b = []
    mixed_helper_a = []
    mixed_helper_b = []

    def mixed_pa():
        mixed_phone_a.extend(send_3_sequential("PhoneA", 0))
    def mixed_pb():
        mixed_phone_b.extend(send_3_sequential("PhoneB", 5))
    def mixed_ha():
        mixed_helper_a.extend(send_3_helper("HelperA", 0))
    def mixed_hb():
        mixed_helper_b.extend(send_3_helper("HelperB", 3))

    threads = [
        threading.Thread(target=mixed_pa),
        threading.Thread(target=mixed_pb),
        threading.Thread(target=mixed_ha),
        threading.Thread(target=mixed_hb),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    mixed_results = sorted(
        mixed_phone_a + mixed_phone_b + mixed_helper_a + mixed_helper_b,
        key=lambda r: r["label"],
    )
    print_results(mixed_results)
    save_results(mixed_results, "mixed_workload.txt")

    mixed_phone = [r for r in mixed_phone_a + mixed_phone_b if r["status"] == "OK"]
    mixed_helper = [r for r in mixed_helper_a + mixed_helper_b if r["status"] == "OK"]

    if mixed_phone:
        mp_ttft = max(r["ttft_ms"] for r in mixed_phone)
        mp_tps = min(r["tps"] for r in mixed_phone)
        print(f"\n  Phone agents worst:  TTFT={mp_ttft}ms  TPS={mp_tps}")
    if mixed_helper:
        mh_ttft = max(r["ttft_ms"] for r in mixed_helper)
        mh_tps = min(r["tps"] for r in mixed_helper)
        print(f"  Helper agents worst: TTFT={mh_ttft}ms  TPS={mh_tps}")

    print(f"\n  VRAM: {BOLD}{get_vram_gb():.2f} GB{NC}")

    # ══════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════
    print(f"\n{BOLD}═══════════════════════════════════════════════════════{NC}")
    print(f"{BOLD}  VERDICT{NC}")
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")

    vram_mb = get_vram_mb()
    vram_gb = get_vram_gb()
    vllm_vram_mb = get_vllm_vram_mb()
    vllm_vram_gb = vllm_vram_mb / 1024
    desktop_mb = vram_mb - vllm_vram_mb

    print(f"\n  {BOLD}VRAM Breakdown:{NC}")
    print(f"    vLLM process:    {vllm_vram_gb:.2f} GB ({vllm_vram_mb} MiB)")
    print(f"    Desktop/other:   {desktop_mb/1024:.2f} GB ({desktop_mb} MiB)")
    print(f"    Total GPU:       {vram_gb:.2f} GB ({vram_mb} MiB)")

    # Analyze
    s_ok = [r for r in single_results if r["status"] == "OK"]
    d_ok = [r for r in dual_results if r["status"] == "OK"]

    s_ttft_max = max((r["ttft_ms"] for r in s_ok), default=0)
    s_tps_min = min((r["tps"] for r in s_ok), default=0)
    d_ttft_max = max((r["ttft_ms"] for r in d_ok), default=0)
    d_tps_min = min((r["tps"] for r in d_ok), default=0)

    # Mixed workload stats
    m_phone_ok = [r for r in (mixed_phone_a + mixed_phone_b) if r["status"] == "OK"]
    m_helper_ok = [r for r in (mixed_helper_a + mixed_helper_b) if r["status"] == "OK"]
    m_all_ok = m_phone_ok + m_helper_ok

    m_phone_ttft = max((r["ttft_ms"] for r in m_phone_ok), default=0)
    m_phone_tps = min((r["tps"] for r in m_phone_ok), default=0)
    m_helper_ttft = max((r["ttft_ms"] for r in m_helper_ok), default=0)
    m_helper_tps = min((r["tps"] for r in m_helper_ok), default=0)

    print()
    print(
        f"  {BOLD}{'':20}  {'Single':10}  {'2-Phone':10}  {'Mixed-Phone':12}  {'Mixed-Helper':12}  {'Target':10}{NC}"
    )
    print("  " + "─" * 82)

    s_ttft_c = GREEN if s_ttft_max <= 300 else RED
    d_ttft_c = GREEN if d_ttft_max <= 300 else RED
    mp_ttft_c = GREEN if m_phone_ttft <= 300 else RED
    mh_ttft_c = GREEN if m_helper_ttft <= 300 else RED
    print(
        f"  {'TTFT (worst)':20}  {s_ttft_c}{s_ttft_max}ms{'':<6}{NC}  "
        f"{d_ttft_c}{d_ttft_max}ms{'':<6}{NC}  "
        f"{mp_ttft_c}{m_phone_ttft}ms{'':<8}{NC}  "
        f"{mh_ttft_c}{m_helper_ttft}ms{'':<8}{NC}  <300ms"
    )

    s_tps_c = GREEN if s_tps_min >= 30 else RED
    d_tps_c = GREEN if d_tps_min >= 30 else RED
    mp_tps_c = GREEN if m_phone_tps >= 20 else RED
    mh_tps_c = GREEN if m_helper_tps >= 20 else RED
    print(
        f"  {'TPS (worst)':20}  {s_tps_c}{s_tps_min}t/s{'':<4}{NC}  "
        f"{d_tps_c}{d_tps_min}t/s{'':<4}{NC}  "
        f"{mp_tps_c}{m_phone_tps}t/s{'':<6}{NC}  "
        f"{mh_tps_c}{m_helper_tps}t/s{'':<6}{NC}  >30/20"
    )

    vram_c = GREEN if vllm_vram_mb <= 20992 else RED
    print(
        f"  {'VRAM (vLLM)':20}  {vram_c}{vllm_vram_gb:.2f}GB{'':<4}{NC}  "
        f"{vram_c}{vllm_vram_gb:.2f}GB{'':<4}{NC}  "
        f"{vram_c}{vllm_vram_gb:.2f}GB{'':<6}{NC}  "
        f"{vram_c}{vllm_vram_gb:.2f}GB{'':<6}{NC}  <20.5GB"
    )

    print()
    all_pass = (
        s_ttft_max <= 300
        and d_ttft_max <= 300
        and s_tps_min >= 30
        and d_tps_min >= 30
        and vllm_vram_mb <= 20992
    )

    if all_pass:
        print(f"  {GREEN}{BOLD}2-PHONE TARGETS MET{NC}")
    else:
        print(f"  {RED}{BOLD}2-PHONE TARGETS NOT MET{NC}")

    # Mixed workload pass (phone agents meet phone targets, helpers just need to work)
    mixed_pass = (
        m_phone_ttft <= 400
        and m_phone_tps >= 20
        and len(m_helper_ok) >= 4
    )
    if mixed_pass:
        print(f"  {GREEN}{BOLD}MIXED WORKLOAD (2+2) VIABLE{NC}")
    else:
        print(f"  {YELLOW}{BOLD}MIXED WORKLOAD (2+2) NEEDS WORK{NC}")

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
