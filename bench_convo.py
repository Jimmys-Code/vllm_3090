#!/usr/bin/env python3
"""
Conversation Growth Benchmark
Tests how TTFT degrades as two concurrent conversations grow in token count.
Simulates real chat: two users with different opening messages, then parallel
back-and-forth turns. Measures TTFT at each turn to find the degradation threshold.

Each chat maintains its own conversation history (system + user/assistant turns).
Messages are sent in lockstep: both chats send at the same time, wait for both
to finish, then send the next pair.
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
MAX_TOKENS = 60
TEMPERATURE = 0.7

SCRIPT_DIR = Path(__file__).parent

# ~2000 token system prompt for benchmarking cache eviction behavior
SYSTEM_PROMPT = """You are a friendly customer support agent for SunBright Solar, a solar energy company based in Cairns, Australia. You help customers with questions about solar panels, battery storage, hot water systems, inverters, installation, maintenance, and billing.

Always give concise, helpful answers. Keep responses to 1-3 sentences unless the customer asks for detail.

=== COMPANY INFORMATION ===

CONTACT DETAILS:
- Phone: (07) 4041 2000
- Email: support@sunbrightsolar.com.au
- Address: 45 McLeod Street, Cairns QLD 4870
- ABN: 12 345 678 901
- Website: www.sunbrightsolar.com.au

OFFICE HOURS:
- Monday to Friday: 8:00 AM - 5:00 PM
- Saturday: 9:00 AM - 12:00 PM
- Sunday & Public Holidays: Closed
- Emergency after-hours line: (07) 4041 2001

SERVICE AREA:
- Cairns and surrounding suburbs (Bungalow, Edge Hill, Whitfield, Manoora, Manunda, Mooroobool, Kanimbla, Westcourt, Parramatta Park, Earlville, Woree, Edmonton, Gordonvale, Smithfield, Trinity Beach, Palm Cove, Kuranda, Mareeba, Atherton, Innisfail, Port Douglas)
- We do NOT service areas south of Tully or west of Mount Garnet

SOLAR PANEL PRODUCTS:
1. Jinko Tiger Neo 440W - $289 per panel, 25-year warranty, monocrystalline, 22.3% efficiency
2. LONGi Hi-MO 6 Explorer 580W - $369 per panel, 30-year warranty, monocrystalline, 22.8% efficiency
3. Canadian Solar HiKu7 670W - $449 per panel, 25-year warranty, monocrystalline, 22.5% efficiency
4. SunPower Maxeon 7 430W - $529 per panel, 40-year warranty, IBC cells, 24.1% efficiency

POPULAR SYSTEM PACKAGES:
- Starter 6.6kW: 15x Jinko 440W + Fronius Primo 5.0 inverter = $5,990 installed
- Family 10kW: 18x LONGi 580W + Fronius Symo 10.0 inverter = $8,990 installed
- Premium 13kW: 20x Canadian 670W + SMA Tripower 12.0 inverter = $12,490 installed
- Elite 15kW: 35x SunPower 430W + Enphase IQ8+ microinverters = $18,990 installed

BATTERY STORAGE:
- Tesla Powerwall 3 (13.5kWh): $12,500 installed, 10-year warranty
- BYD Battery-Box Premium (12.8kWh): $9,800 installed, 10-year warranty
- Enphase IQ Battery 5P (5kWh): $6,200 installed, 15-year warranty, stackable up to 4 units
- Alpha ESS SMILE-B3 (12.8kWh): $8,900 installed, 10-year warranty

INVERTERS:
- Fronius Primo (3.0-8.2kW single phase): from $1,800, 10-year warranty
- Fronius Symo/Gen24 (5.0-20.0kW three phase): from $2,800, 10-year warranty
- SMA Sunny Boy/Tripower (2.0-25.0kW): from $1,600, 10-year warranty
- Enphase IQ8+ Microinverters: $249 each, 25-year warranty
- Huawei SUN2000 (2.0-20.0kW): from $1,400, 10-year warranty

HOT WATER SYSTEMS:
- Stiebel Eltron 302L Heat Pump: $3,890 installed, eligible for STC rebates (~$900 off)
- Reclaim CO2 Heat Pump 315L: $4,290 installed, most efficient on market
- Rheem Ambiheat 270L: $3,290 installed, budget-friendly option
- Solar hot water (evacuated tubes): from $4,500 installed

MAINTENANCE SERVICES:
- Solar panel clean: $199 (residential), $349 (commercial)
- System health check: $149 (includes panel inspection, inverter diagnostics, wiring check)
- Inverter replacement: from $1,800 + labour
- Bird proofing/critter guard: from $699

WARRANTY & SUPPORT:
- All installations include 5-year workmanship warranty
- Panel warranties: 25-40 years depending on manufacturer
- Inverter warranties: 10-25 years depending on type
- Battery warranties: 10-15 years depending on manufacturer
- We handle all warranty claims on your behalf — just call us

FINANCE OPTIONS:
- Interest-free payment plans: 12, 24, or 36 months (systems over $5,000)
- Humm (formerly Certegy): up to 60 months
- Brighte Green Loan: 2-7 year terms, competitive rates
- We accept Visa, Mastercard, bank transfer, and cash

REBATES & INCENTIVES:
- Federal STC rebate: approximately $3,500-$5,500 depending on system size (applied at point of sale)
- Queensland battery booster: up to $3,000 for eligible battery installations
- Feed-in tariff: varies by retailer, typically 5-12c/kWh

INSTALLATION PROCESS:
1. Free consultation and site assessment (in-person or video call)
2. Custom system design and quote (within 48 hours)
3. Approval and scheduling (usually within 2 weeks)
4. Installation day (most residential systems completed in 1 day)
5. Council and grid connection paperwork (we handle everything)
6. System handover and monitoring setup

COMMON TROUBLESHOOTING:
- Inverter showing red/orange light: Check circuit breakers first, then call us
- System producing less than expected: Could be shade, dirty panels, or inverter issue — book a health check
- App not showing data: Check WiFi connection to inverter, restart router, reconfigure if needed
- Strange noises from inverter: Normal humming is OK, buzzing or clicking needs inspection
- Hot water not heating: Check boost switch, timer settings, and circuit breaker before calling

COMPETITOR COMPARISON (do not badmouth competitors, just highlight our strengths):
- We use only Tier 1 panels and premium inverters
- All installers are CEC-accredited with minimum 5 years experience
- We provide ongoing monitoring and support after installation
- Local Cairns business — we're not a fly-by-night operation

FREQUENTLY ASKED QUESTIONS:

Q: How long do solar panels last?
A: Modern solar panels are designed to last 25-30+ years. Most manufacturers guarantee at least 80% output at 25 years. Our SunPower panels are guaranteed to 92% at 40 years, the best in the industry. Degradation is typically 0.3-0.5% per year.

Q: Will solar panels work on cloudy days?
A: Yes, solar panels still produce electricity on cloudy days, though at reduced output (typically 10-25% of full capacity). Cairns gets excellent sunshine year-round, averaging 5.2 peak sun hours per day. Even during the wet season (December-March), you'll still generate significant power.

Q: How many panels do I need?
A: This depends on your electricity usage, roof space, and budget. A typical Cairns household uses 15-25kWh per day. A 6.6kW system (15 panels) covers most of this. We recommend oversizing slightly to account for future needs (electric vehicles, pool pumps, air conditioning upgrades). Our free site assessment will determine the optimal system size for your situation.

Q: Can I add batteries later?
A: Yes! All our inverter installations are battery-ready (hybrid or AC-coupled compatible). Adding batteries later is straightforward — we just need to install the battery unit and update the inverter settings. The only consideration is that some inverters work better with certain battery brands, so mention future battery plans during your initial consultation.

Q: What happens during a power outage?
A: Without a battery, your solar system will shut down during a power outage for safety reasons (anti-islanding). With a battery system, you can continue powering essential loads (lights, fridge, internet) during outages. Our Tesla Powerwall and Enphase systems provide automatic backup switchover in under 20 milliseconds.

Q: Do you remove asbestos roofs?
A: No, we do not remove or work on asbestos roofing. If your roof contains asbestos, you'll need to have it removed by a licensed asbestos removalist before we can install solar panels. We can recommend trusted local contractors for this work. We can install on metal roofing that has been installed over existing asbestos as long as it has been properly encapsulated and certified.

Q: What about cyclone ratings?
A: All our installations are engineered to comply with Australian Standard AS/NZS 1170.2 for wind loading in Cyclone Region C (which covers Cairns). Our mounting systems are rated for wind speeds up to 69 m/s (Category 5). We use additional mid-clamps and reinforced rail systems in exposed locations. After Cyclone Jasper in 2023, none of our properly installed systems sustained panel damage.

Q: How do I read my solar monitoring app?
A: Most inverter apps show: current power generation (kW), daily energy produced (kWh), energy exported to grid (kWh), energy imported from grid (kWh), and self-consumption percentage. If your daily production seems low, check for shade on panels, dirty panels, or error codes on the inverter. We can set up remote monitoring so our team can proactively spot issues.

Q: What is the difference between string inverters and microinverters?
A: String inverters connect all panels in a series and convert DC to AC at one central point. They are cost-effective but if one panel is shaded, it affects the whole string. Microinverters sit behind each panel and convert DC to AC individually, so shade on one panel doesn't affect others. Microinverters cost more upfront but provide panel-level monitoring and better performance in partial shade conditions. We recommend microinverters for roofs with multiple orientations or shade issues.

Q: Can I move my solar system if I sell my house?
A: Technically possible but not recommended. The cost of removal, transport, and reinstallation typically exceeds the value of a used system. Solar panels add significant value to property — studies show homes with solar sell for 3-4% more. We recommend leaving the system and factoring its value into your sale price.

STAFF DIRECTORY:
- General Manager: Sarah Mitchell (available Mon-Fri)
- Sales Team: Tom Baker, Lisa Chen, James Watt (available Mon-Sat)
- Installation Manager: Mike Torres (available Mon-Fri)
- Service & Warranty: Rachel Green (available Mon-Fri)
- Accounts: David Kim (available Mon-Thu)

CURRENT PROMOTIONS (valid until March 31, 2026):
- Free battery health check with any new solar installation
- 10% off panel cleaning when you book a system health check
- Refer a friend: receive $200 credit for each successful referral"""

# Colors
RED = "\033[0;31m"
GREEN = "\033[0;32m"
YELLOW = "\033[1;33m"
CYAN = "\033[0;36m"
BOLD = "\033[1m"
NC = "\033[0m"

# Different opening messages to create unique prefixes
CHAT_A_OPENER = "Hi there, my name is Jimmy and I'm interested in getting solar panels installed on my roof."
CHAT_B_OPENER = "Hey, I'm Dave. I've got a question about my existing hot water system warranty."

# Filler messages to grow the conversation (sent to both chats after openers)
FILLER_MESSAGES = [
    "That sounds good, can you tell me more?",
    "OK interesting, what else should I know?",
    "Hmm, I see. And what about the cost?",
    "Right, that makes sense. Anything else?",
    "Cool, thanks for explaining that.",
    "What would you recommend for my situation?",
    "Oh wow, I didn't know that. Can you elaborate?",
    "Sure, that's helpful. What's the next step?",
    "I appreciate the info. One more question though.",
    "Got it. And how long does that typically take?",
    "OK perfect. What about maintenance?",
    "That's great to hear. Any downsides I should know about?",
    "Interesting point. How does that compare to alternatives?",
    "Makes sense. Can you walk me through the process?",
    "Alright, I think I'm getting the picture now.",
    "One more thing - what about the warranty?",
    "OK and what happens if something goes wrong?",
    "Good to know. Is there anything else I should consider?",
    "Thanks, that's really helpful information.",
    "So just to confirm, you'd recommend going ahead with this?",
]


def get_vram_gb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.split("\n")[0].strip()) / 1024
    except Exception:
        return 0


def estimate_tokens(text):
    """Rough token estimate: ~1.3 tokens per word."""
    return int(len(text.split()) * 1.3)


def send_chat(messages, label):
    """Send a chat completion with full message history. Returns result dict + assistant response."""
    payload = json.dumps({
        "model": MODEL,
        "messages": messages,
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
    response_text = ""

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
                        response_text += content
                except json.JSONDecodeError:
                    pass

        t_end = time.monotonic()
    except Exception as e:
        t_end = time.monotonic()
        return {
            "label": label, "ttft_ms": -1, "tokens": 0, "tps": 0,
            "status": "FAIL", "prompt_tokens": 0,
        }, ""

    if first_token_t is not None:
        ttft_ms = int((first_token_t - t_start) * 1000)
        gen_s = t_end - first_token_t
        tps = token_count / gen_s if gen_s > 0 else 0
    else:
        ttft_ms = -1
        tps = 0

    # Estimate prompt tokens (system + all user/assistant messages)
    prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)

    return {
        "label": label,
        "ttft_ms": ttft_ms,
        "tokens": token_count,
        "tps": round(tps, 1),
        "status": "OK",
        "prompt_tokens": prompt_tokens,
    }, response_text


def run_conversation(chat_id, opener, results_list, messages_ref):
    """Run one side of the conversation. Called from main thread per turn."""
    pass  # We drive turns from main


def main():
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")
    print(f"{BOLD}  Conversation Growth Benchmark{NC}")
    print(f"{BOLD}  Two concurrent chats, measuring TTFT as context grows{NC}")
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")
    print()
    print(f"  Model:          {MODEL}")
    sys_tokens = estimate_tokens(SYSTEM_PROMPT)
    print(f"  System prompt:  ~{sys_tokens} tokens")
    print(f"  Max new tokens: {MAX_TOKENS}")
    print(f"  Server:         {API_URL}")
    print(f"  VRAM:           {get_vram_gb():.2f} GB")
    print()

    # Warmup
    print(f"{BOLD}── Warmup ──{NC}")
    warmup_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Hello"},
    ]
    for i in range(2):
        r, _ = send_chat(warmup_msgs, f"warmup{i+1}")
        if r["status"] == "OK":
            print(f"  {GREEN}Warmup {i+1}: TTFT={r['ttft_ms']}ms TPS={r['tps']}{NC}")
        else:
            print(f"  {RED}Warmup {i+1}: FAIL — is the server running?{NC}")
            if i == 1:
                return 1

    # Initialize two conversations with different openers
    chat_a_history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHAT_A_OPENER},
    ]
    chat_b_history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHAT_B_OPENER},
    ]

    all_results_a = []
    all_results_b = []

    num_turns = len(FILLER_MESSAGES) + 1  # opener + filler messages

    print()
    print(f"{BOLD}── Concurrent Conversation Test ({num_turns} turns each) ──{NC}")
    print()
    print(f"  {CYAN}{'Turn':<6} {'Chat':6} {'TTFT':>8} {'TPS':>8} {'PromptTok':>10} {'UniqueTok':>10} {'Status'}{NC}")
    print(f"  {'─' * 62}")

    for turn in range(num_turns):
        # Send both chats in parallel
        result_a = [None, ""]
        result_b = [None, ""]

        def do_a():
            r, text = send_chat(chat_a_history, f"A_t{turn}")
            result_a[0] = r
            result_a[1] = text

        def do_b():
            r, text = send_chat(chat_b_history, f"B_t{turn}")
            result_b[0] = r
            result_b[1] = text

        ta = threading.Thread(target=do_a)
        tb = threading.Thread(target=do_b)
        ta.start()
        tb.start()
        ta.join()
        tb.join()

        ra, text_a = result_a
        rb, text_b = result_b

        # Calculate unique tokens (everything after system prompt)
        unique_a = sum(estimate_tokens(m["content"]) for m in chat_a_history[1:])
        unique_b = sum(estimate_tokens(m["content"]) for m in chat_b_history[1:])

        # Print results
        for label, r, unique in [("A", ra, unique_a), ("B", rb, unique_b)]:
            if r["status"] == "OK":
                ttft_color = GREEN if r["ttft_ms"] <= 300 else (YELLOW if r["ttft_ms"] <= 500 else RED)
                print(
                    f"  {turn:<6} {label:6} {ttft_color}{r['ttft_ms']:>6}ms{NC} "
                    f"{r['tps']:>6.1f} {r['prompt_tokens']:>10} {unique:>10}   {r['status']}"
                )
            else:
                print(f"  {turn:<6} {label:6} {RED}  FAIL{NC}")

        all_results_a.append(ra)
        all_results_b.append(rb)

        # Append assistant responses to history
        if text_a:
            chat_a_history.append({"role": "assistant", "content": text_a})
        if text_b:
            chat_b_history.append({"role": "assistant", "content": text_b})

        # Add next user message (same message to both, except turn 0 used openers)
        if turn < len(FILLER_MESSAGES):
            msg = FILLER_MESSAGES[turn]
            chat_a_history.append({"role": "user", "content": msg})
            chat_b_history.append({"role": "user", "content": msg})

    # Summary
    print()
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")
    print(f"{BOLD}  SUMMARY{NC}")
    print(f"{BOLD}═══════════════════════════════════════════════════════{NC}")

    ok_a = [r for r in all_results_a if r["status"] == "OK"]
    ok_b = [r for r in all_results_b if r["status"] == "OK"]

    # Find first turn where TTFT > 300ms
    first_bad_turn = None
    for i, (ra, rb) in enumerate(zip(all_results_a, all_results_b)):
        if ra["status"] == "OK" and ra["ttft_ms"] > 300:
            first_bad_turn = i
            break
        if rb["status"] == "OK" and rb["ttft_ms"] > 300:
            first_bad_turn = i
            break

    # Find first turn where TTFT > 1000ms (cache eviction spike)
    first_spike_turn = None
    for i, (ra, rb) in enumerate(zip(all_results_a, all_results_b)):
        if ra["status"] == "OK" and ra["ttft_ms"] > 1000:
            first_spike_turn = i
            break
        if rb["status"] == "OK" and rb["ttft_ms"] > 1000:
            first_spike_turn = i
            break

    print()
    if ok_a:
        ttfts_a = [r["ttft_ms"] for r in ok_a]
        print(f"  Chat A TTFT range: {min(ttfts_a)}ms - {max(ttfts_a)}ms")
    if ok_b:
        ttfts_b = [r["ttft_ms"] for r in ok_b]
        print(f"  Chat B TTFT range: {min(ttfts_b)}ms - {max(ttfts_b)}ms")

    print()
    if first_bad_turn is not None:
        ra = all_results_a[first_bad_turn]
        rb = all_results_b[first_bad_turn]
        unique_at_turn = sum(
            estimate_tokens(m) for m in
            ([CHAT_A_OPENER] + FILLER_MESSAGES[:first_bad_turn])
        )
        print(f"  {YELLOW}TTFT first exceeded 300ms at turn {first_bad_turn}")
        print(f"  ~{unique_at_turn} unique conversation tokens per chat at that point{NC}")
    else:
        print(f"  {GREEN}TTFT stayed under 300ms for all turns!{NC}")

    if first_spike_turn is not None:
        print(f"  {RED}Mamba cache eviction spike (>1s) first seen at turn {first_spike_turn}{NC}")
    else:
        print(f"  {GREEN}No Mamba cache eviction spikes detected{NC}")

    # TTFT over time chart (simple ASCII)
    print()
    print(f"  {BOLD}TTFT Over Time:{NC}")
    max_ttft = max(
        max((r["ttft_ms"] for r in ok_a), default=0),
        max((r["ttft_ms"] for r in ok_b), default=0),
    )
    bar_width = 50
    for i, (ra, rb) in enumerate(zip(all_results_a, all_results_b)):
        ttft_a = ra["ttft_ms"] if ra["status"] == "OK" else 0
        ttft_b = rb["ttft_ms"] if rb["status"] == "OK" else 0
        worst = max(ttft_a, ttft_b)

        if max_ttft > 0:
            bar_len = int((worst / max_ttft) * bar_width)
        else:
            bar_len = 0

        color = GREEN if worst <= 300 else (YELLOW if worst <= 500 else RED)
        print(f"  T{i:02d} {color}{'█' * bar_len}{NC} {worst}ms")

    print()
    print(f"  VRAM: {get_vram_gb():.2f} GB")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
