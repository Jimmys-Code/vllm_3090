#!/usr/bin/env python3
"""CLI concurrency benchmark — mirrors web_conc.py autorun with rich live display."""

import subprocess
import json
import time
import threading
import queue
import random
import statistics
import argparse
from datetime import datetime, timezone

from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.text import Text
from rich.columns import Columns
from rich import box

console = Console()

# ── Config ───────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "api_url": "http://localhost:8000/v1/chat/completions",
    "model": "",
    "system_prompt": "Keep all responses less than 2 sentences.",
    "temperature": 0.7,
    "max_tokens": 4096,
    "enable_thinking": False,
}

PUNCTUATION = set(".,;:!?")

# ── RAG simulation word pool (matches web_conc.py) ───────────────────────────

RAG_WORDS = (
    "the of and to a in is that it was for on are with as his they be at one "
    "have this from by hot but some what there we can out other were all your "
    "when up use word how said an each she which do their time if will way about "
    "many then them would write like so these her long make thing see him two has "
    "look more day could go come did my sound no most number who over know water "
    "than call first may down side been now find head stand own page should country "
    "found answer school grow study still learn plant cover food sun four thought "
    "let keep eye never last door between city tree cross since hard start might "
    "story saw far sea draw left late run while press close night real life few "
    "stop open seem together next white children begin got walk example ease paper "
    "often always music those both mark book letter until mile river car feet care "
    "second group carry took rain eat room friend began idea fish mountain north "
    "once base hear horse cut sure watch color face wood main enough plain girl "
    "usual young ready above ever red list though feel talk bird soon body dog "
    "family direct pose leave song measure state product black short numeral class "
    "wind question happen complete ship area half rock order fire south problem "
    "piece told knew pass farm top whole king size heard best hour better true "
    "during hundred remember step early hold west ground interest reach fast verb "
    "sing listen six table travel less morning ten simple several vowel toward war "
    "lay against pattern slow center love person money serve appear road map science "
    "rule govern pull cold notice voice fall power town fine fly unit lead cry dark "
    "machine note wait plan figure star box noun field rest correct able pound done "
    "beauty drive stood contain front teach week final gave green oh quick develop "
    "sleep warm free minute strong special mind behind clear tail produce fact street "
    "inch lot nothing course stay wheel full force blue object decide surface deep "
    "moon island foot yet busy test record boat common gold possible plane age dry "
    "wonder laugh thousand ago ran check game shape yes miss brought heat snow bed "
    "bring sit perhaps fill east weight language among"
).split()


def generate_rag_context(token_count):
    """Generate random filler text to simulate RAG retrieval context."""
    words = []
    sentence_len = random.randint(8, 20)
    for i in range(token_count):
        word = random.choice(RAG_WORDS)
        if i == 0 or len(words) >= sentence_len:
            word = word.capitalize()
            if words:
                words[-1] += "."
            sentence_len = len(words) + random.randint(8, 20)
        words.append(word)
    if words:
        words[-1] += "."
    return " ".join(words)


SAMPLE_MESSAGES = [
    "What is the capital of France?",
    "Explain quantum computing in simple terms.",
    "Write a short poem about the ocean.",
    "What are the main differences between Python and JavaScript?",
    "Summarize the plot of Romeo and Juliet.",
    "How does photosynthesis work?",
    "What is the meaning of life?",
    "Explain how a car engine works.",
    "What are three interesting facts about space?",
    "Describe the water cycle in detail.",
    "What is machine learning?",
    "How do vaccines work?",
    "Explain the theory of relativity simply.",
    "What causes earthquakes?",
    "How does the internet work?",
    "What are the benefits of meditation?",
    "Explain blockchain technology.",
    "What is the greenhouse effect?",
    "How do airplanes fly?",
    "What is the history of the printing press?",
]

# ── TTFT color thresholds (ms) ───────────────────────────────────────────────

TTFT_GREEN = 300
TTFT_YELLOW = 600
TTFT_ORANGE = 1000


def ttft_color(ttft_s):
    if ttft_s is None:
        return "dim"
    ms = ttft_s * 1000
    if ms < TTFT_GREEN:
        return "green"
    if ms < TTFT_YELLOW:
        return "yellow"
    if ms < TTFT_ORANGE:
        return "dark_orange"
    return "red"


def tps_color(tps):
    if tps >= 35:
        return "green"
    if tps >= 30:
        return "yellow"
    if tps >= 20:
        return "dark_orange"
    return "red"


# ── Bot ──────────────────────────────────────────────────────────────────────

class Bot:
    def __init__(self, bot_id, config):
        self.bot_id = bot_id
        self.config = config
        self.messages = []
        self.msg_queue = queue.Queue()
        self.metrics = []
        self.message_seq = 0
        self.lock = threading.Lock()
        self.alive = True
        self.status = "idle"
        self.current_content = ""

    def stop(self):
        self.alive = False
        self.msg_queue.put(None)


def bot_worker(bot, on_metric):
    """Dedicated thread per bot — processes queued messages sequentially."""
    while bot.alive:
        try:
            item = bot.msg_queue.get(timeout=1)
        except queue.Empty:
            continue
        if item is None:
            break

        user_text, enqueue_time = item
        bot.message_seq += 1
        seq = bot.message_seq
        queue_wait = time.perf_counter() - enqueue_time

        bot.messages.append({"role": "user", "content": user_text})
        bot.status = "generating"
        bot.current_content = ""

        # Build API payload
        api_messages = []
        sys_prompt = bot.config.get("system_prompt", "")
        if sys_prompt:
            api_messages.append({"role": "system", "content": sys_prompt})
        api_messages.extend({"role": m["role"], "content": m["content"]} for m in bot.messages)

        # RAG simulation: prepend random context to the last user message (not stored in history)
        rag_words = bot.config.get("rag_words", 0)
        if rag_words > 0 and api_messages and api_messages[-1]["role"] == "user":
            rag_text = generate_rag_context(rag_words)
            api_messages[-1] = {
                "role": "user",
                "content": f"Context:\n{rag_text}\n\nQuestion: {api_messages[-1]['content']}",
            }

        payload = json.dumps({
            "model": bot.config["model"],
            "messages": api_messages,
            "max_tokens": bot.config["max_tokens"],
            "temperature": bot.config["temperature"],
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bot.config["enable_thinking"]},
        })

        api_url = bot.config["api_url"]
        curl_args = ["curl", "-s", "-N", api_url,
                     "-H", "Content-Type: application/json",
                     "-d", payload]
        if api_url.startswith("https"):
            curl_args.insert(3, "-k")

        t_start = time.perf_counter()
        timestamp_iso = datetime.now(timezone.utc).isoformat()
        t_first_token = None
        t_first_punct = None
        usage_data = None
        content_text = ""
        thinking_text = ""

        try:
            proc = subprocess.Popen(curl_args, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            buf = ""
            for chunk in iter(lambda: proc.stdout.read(1), ""):
                buf += chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                        if obj.get("usage"):
                            usage_data = obj["usage"]

                        choices = obj.get("choices", [])
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})

                        rc = delta.get("reasoning_content") or ""
                        if rc:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            thinking_text += rc

                        c = delta.get("content") or ""
                        if c:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            if t_first_punct is None and any(ch in PUNCTUATION for ch in c):
                                t_first_punct = time.perf_counter()
                            content_text += c
                            bot.current_content = content_text
                    except (json.JSONDecodeError, KeyError):
                        continue
            proc.wait()
        except Exception as e:
            content_text = f"Error: {e}"

        t_end = time.perf_counter()

        # Compute metrics
        ttft = (t_first_token - t_start) if t_first_token else None
        ttfp = (t_first_punct - t_start) if t_first_punct else None
        total_dur = t_end - t_start
        gen_dur = (t_end - t_first_token) if t_first_token else None

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        tps = 0.0

        if usage_data:
            prompt_tokens = usage_data.get("prompt_tokens", 0)
            completion_tokens = usage_data.get("completion_tokens", 0)
            total_tokens = usage_data.get("total_tokens", prompt_tokens + completion_tokens)
            if completion_tokens > 0 and gen_dur and gen_dur > 0:
                tps = completion_tokens / gen_dur

        metric = {
            "bot_id": bot.bot_id,
            "message_seq": seq,
            "timestamp": timestamp_iso,
            "ttft_s": round(ttft, 4) if ttft is not None else None,
            "ttfp_s": round(ttfp, 4) if ttfp is not None else None,
            "total_duration_s": round(total_dur, 4),
            "generation_duration_s": round(gen_dur, 4) if gen_dur is not None else None,
            "conv_size_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "tokens_per_second": round(tps, 2),
            "queue_wait_s": round(queue_wait, 4),
            "question": user_text[:60],
        }

        with bot.lock:
            bot.metrics.append(metric)

        bot.messages.append({"role": "assistant", "content": content_text})
        bot.status = "idle"
        bot.current_content = ""

        on_metric(metric)


# ── Display ──────────────────────────────────────────────────────────────────

class BenchDisplay:
    def __init__(self, bots, duration_s):
        self.bots = bots
        self.duration_s = duration_s
        self.all_metrics = []
        self.lock = threading.Lock()
        self.start_time = time.perf_counter()
        self.finished = False

    def on_metric(self, metric):
        with self.lock:
            self.all_metrics.append(metric)

    def elapsed(self):
        return time.perf_counter() - self.start_time

    def remaining(self):
        return max(0, self.duration_s - self.elapsed())

    def build_header(self):
        elapsed = self.elapsed()
        remaining = self.remaining()
        total_msgs = len(self.all_metrics)
        pct = min(100, (elapsed / self.duration_s) * 100)

        bar_width = 30
        filled = int(bar_width * pct / 100)
        bar = "█" * filled + "░" * (bar_width - filled)

        status = "FINISHED" if self.finished else "RUNNING"
        status_color = "green" if self.finished else "cyan"

        header = Text()
        header.append(f" [{status}] ", style=f"bold {status_color}")
        header.append(f"{bar} ", style="blue")
        header.append(f"{pct:.0f}% ", style="bold white")
        header.append(f"| {elapsed:.0f}s / {self.duration_s}s ", style="dim")
        header.append(f"| {total_msgs} msgs", style="bold yellow")
        return Panel(header, title="Concurrency Benchmark", border_style="blue")

    def build_bot_status(self):
        table = Table(box=box.SIMPLE_HEAVY, expand=True, show_edge=False)
        table.add_column("Bot", style="bold", width=8)
        table.add_column("Status", width=12)
        table.add_column("Msgs", justify="right", width=5)
        table.add_column("Last TTFT", justify="right", width=10)
        table.add_column("Last TPS", justify="right", width=10)
        table.add_column("Conv Size", justify="right", width=10)
        table.add_column("Queue", justify="right", width=6)

        for bot in self.bots:
            color = ["blue", "magenta", "red", "green", "yellow", "cyan", "bright_magenta", "bright_green"][
                int(bot.bot_id.split("_")[1]) % 8
            ]
            with bot.lock:
                metrics = list(bot.metrics)

            last = metrics[-1] if metrics else None
            status_style = "bold cyan" if bot.status == "generating" else "dim"

            ttft_str = "—"
            ttft_style = "dim"
            tps_str = "—"
            tps_style = "dim"

            if last:
                if last["ttft_s"] is not None:
                    ttft_str = f"{last['ttft_s']*1000:.0f}ms"
                    ttft_style = ttft_color(last["ttft_s"])
                if last["tokens_per_second"] > 0:
                    tps_str = f"{last['tokens_per_second']:.1f}"
                    tps_style = tps_color(last["tokens_per_second"])

            table.add_row(
                Text(bot.bot_id, style=f"bold {color}"),
                Text(bot.status, style=status_style),
                str(len(metrics)),
                Text(ttft_str, style=ttft_style),
                Text(tps_str, style=tps_style),
                f"{last['conv_size_tokens']:,}" if last else "—",
                str(bot.msg_queue.qsize()),
            )

        return Panel(table, title="Bot Status", border_style="cyan")

    def build_summary(self):
        with self.lock:
            metrics = list(self.all_metrics)

        if not metrics:
            return Panel(Text("Waiting for data...", style="dim"), title="Summary", border_style="yellow")

        ttfts = [m["ttft_s"] for m in metrics if m["ttft_s"] is not None]
        ttfps = [m["ttfp_s"] for m in metrics if m["ttfp_s"] is not None]
        tpss = [m["tokens_per_second"] for m in metrics if m["tokens_per_second"] > 0]
        max_conv = max((m["conv_size_tokens"] for m in metrics), default=0)
        total_compl = sum(m["completion_tokens"] for m in metrics)

        grid = Table(box=None, expand=True, show_header=False, padding=(0, 2))
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)

        def stat_block(label, values, color_fn=None):
            if not values:
                return Text(f"{label}\n—", style="dim")
            avg = statistics.mean(values)
            mn = min(values)
            mx = max(values)
            t = Text()
            t.append(f"{label}\n", style="bold white")
            avg_style = color_fn(avg) if color_fn else "white"
            t.append(f"avg: {avg:.3f}  ", style=avg_style)
            t.append(f"min: {mn:.3f}  ", style="dim")
            t.append(f"max: {mx:.3f}", style="dim")
            if len(values) >= 2:
                p50 = statistics.median(values)
                t.append(f"\np50: {p50:.3f}", style="dim")
            if len(values) >= 20:
                q = statistics.quantiles(values, n=20)
                t.append(f"  p95: {q[-1]:.3f}", style="dim")
            return t

        grid.add_row(
            stat_block("TTFT (s)", ttfts, ttft_color),
            stat_block("TTFP (s)", ttfps),
            stat_block("Tok/s", tpss, tps_color),
        )

        tokens_text = Text()
        tokens_text.append("Tokens\n", style="bold white")
        tokens_text.append(f"max conv: {max_conv:,}  ", style="dim")
        tokens_text.append(f"completion: {total_compl:,}", style="dim")

        grid.add_row(tokens_text, Text(), Text())

        return Panel(grid, title="Summary", border_style="yellow")

    def build_recent_log(self):
        with self.lock:
            recent = list(self.all_metrics[-15:])

        table = Table(box=box.SIMPLE, expand=True, show_edge=False)
        table.add_column("Bot", width=7)
        table.add_column("Seq", justify="right", width=4)
        table.add_column("TTFT", justify="right", width=9)
        table.add_column("TTFP", justify="right", width=9)
        table.add_column("Tok/s", justify="right", width=7)
        table.add_column("Conv", justify="right", width=7)
        table.add_column("C.Tok", justify="right", width=7)
        table.add_column("Dur", justify="right", width=8)
        table.add_column("Question", max_width=40, no_wrap=True)

        for m in recent:
            color = ["blue", "magenta", "red", "green", "yellow", "cyan"][
                int(m["bot_id"].split("_")[1]) % 6
            ]
            ttft_str = f"{m['ttft_s']*1000:.0f}ms" if m["ttft_s"] is not None else "—"
            ttfp_str = f"{m['ttfp_s']*1000:.0f}ms" if m["ttfp_s"] is not None else "—"
            tps_str = f"{m['tokens_per_second']:.1f}" if m["tokens_per_second"] > 0 else "—"

            table.add_row(
                Text(m["bot_id"], style=f"bold {color}"),
                str(m["message_seq"]),
                Text(ttft_str, style=ttft_color(m["ttft_s"])),
                Text(ttfp_str, style=ttft_color(m["ttfp_s"])),
                Text(tps_str, style=tps_color(m["tokens_per_second"]) if m["tokens_per_second"] > 0 else "dim"),
                str(m["conv_size_tokens"]),
                str(m["completion_tokens"]),
                f"{m['total_duration_s']:.1f}s",
                m.get("question", "")[:40],
            )

        return Panel(table, title="Recent Messages", border_style="green")

    def render(self):
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="middle", size=10),
            Layout(name="bottom"),
        )
        layout["middle"].split_row(
            Layout(name="bots", ratio=1),
            Layout(name="summary", ratio=1),
        )

        layout["header"].update(self.build_header())
        layout["bots"].update(self.build_bot_status())
        layout["summary"].update(self.build_summary())
        layout["bottom"].update(self.build_recent_log())

        return layout


# ── Final Report ─────────────────────────────────────────────────────────────

def print_final_report(display):
    console.print()
    console.rule("[bold green]BENCHMARK COMPLETE[/]", style="green")
    console.print()

    metrics = display.all_metrics
    if not metrics:
        console.print("[red]No data collected![/]")
        return

    ttfts = [m["ttft_s"] for m in metrics if m["ttft_s"] is not None]
    ttfps = [m["ttfp_s"] for m in metrics if m["ttfp_s"] is not None]
    tpss = [m["tokens_per_second"] for m in metrics if m["tokens_per_second"] > 0]
    max_conv = max((m["conv_size_tokens"] for m in metrics), default=0)
    total_compl = sum(m["completion_tokens"] for m in metrics)
    total_dur = display.elapsed()

    # Summary table
    summary = Table(title="Final Summary", box=box.DOUBLE_EDGE, border_style="green", expand=False)
    summary.add_column("Metric", style="bold")
    summary.add_column("Avg", justify="right")
    summary.add_column("Min", justify="right")
    summary.add_column("P50", justify="right")
    summary.add_column("P95", justify="right")
    summary.add_column("Max", justify="right")

    def row(label, vals, fmt=".3f", color_fn=None):
        if not vals:
            summary.add_row(label, "—", "—", "—", "—", "—")
            return
        avg = statistics.mean(vals)
        mn = min(vals)
        mx = max(vals)
        p50 = statistics.median(vals) if len(vals) >= 2 else avg
        p95 = statistics.quantiles(vals, n=20)[-1] if len(vals) >= 20 else mx

        def styled(v):
            s = f"{v:{fmt}}"
            if color_fn:
                return f"[{color_fn(v)}]{s}[/]"
            return s

        summary.add_row(label, styled(avg), styled(mn), styled(p50), styled(p95), styled(mx))

    row("TTFT (s)", ttfts, ".3f", ttft_color)
    row("TTFP (s)", ttfps, ".3f")
    row("Tok/s", tpss, ".1f", tps_color)

    console.print(summary)
    console.print()

    # Totals
    totals = Table(title="Totals", box=box.SIMPLE_HEAVY, expand=False)
    totals.add_column("", style="bold")
    totals.add_column("Value", justify="right")
    totals.add_row("Total Messages", str(len(metrics)))
    totals.add_row("Total Duration", f"{total_dur:.1f}s")
    totals.add_row("Max Conv Size", f"{max_conv:,}")
    totals.add_row("Completion Tokens", f"{total_compl:,}")
    totals.add_row("Msgs/min", f"{len(metrics) / (total_dur / 60):.1f}")
    console.print(totals)
    console.print()

    # Per-bot breakdown
    by_bot = {}
    for m in metrics:
        by_bot.setdefault(m["bot_id"], []).append(m)

    bot_table = Table(title="Per-Bot Breakdown", box=box.SIMPLE_HEAVY, expand=False)
    bot_table.add_column("Bot", style="bold")
    bot_table.add_column("Msgs", justify="right")
    bot_table.add_column("Avg TTFT", justify="right")
    bot_table.add_column("Avg TPS", justify="right")
    bot_table.add_column("Max Conv", justify="right")
    bot_table.add_column("Compl Tok", justify="right")

    for bid in sorted(by_bot.keys()):
        bm = by_bot[bid]
        bt = [m["ttft_s"] for m in bm if m["ttft_s"] is not None]
        btps = [m["tokens_per_second"] for m in bm if m["tokens_per_second"] > 0]
        avg_ttft = statistics.mean(bt) if bt else 0
        avg_tps = statistics.mean(btps) if btps else 0
        bp = max((m["conv_size_tokens"] for m in bm), default=0)
        bc = sum(m["completion_tokens"] for m in bm)
        color = ["blue", "magenta", "red", "green", "yellow", "cyan"][int(bid.split("_")[1]) % 6]
        bot_table.add_row(
            Text(bid, style=f"bold {color}"),
            str(len(bm)),
            Text(f"{avg_ttft:.3f}s", style=ttft_color(avg_ttft)),
            Text(f"{avg_tps:.1f}", style=tps_color(avg_tps)),
            f"{bp:,}",
            f"{bc:,}",
        )

    console.print(bot_table)
    console.print()

    # Full message log
    log_table = Table(title="Full Message Log", box=box.SIMPLE, expand=True)
    log_table.add_column("Bot", width=7)
    log_table.add_column("Seq", justify="right", width=4)
    log_table.add_column("TTFT", justify="right", width=9)
    log_table.add_column("TTFP", justify="right", width=9)
    log_table.add_column("Tok/s", justify="right", width=7)
    log_table.add_column("Conv", justify="right", width=7)
    log_table.add_column("C.Tok", justify="right", width=7)
    log_table.add_column("Dur", justify="right", width=8)
    log_table.add_column("QWait", justify="right", width=8)
    log_table.add_column("Time", width=9)

    sorted_metrics = sorted(metrics, key=lambda m: m["timestamp"])
    for m in sorted_metrics:
        color = ["blue", "magenta", "red", "green", "yellow", "cyan"][int(m["bot_id"].split("_")[1]) % 6]
        ttft_str = f"{m['ttft_s']*1000:.0f}ms" if m["ttft_s"] is not None else "—"
        ttfp_str = f"{m['ttfp_s']*1000:.0f}ms" if m["ttfp_s"] is not None else "—"
        tps_str = f"{m['tokens_per_second']:.1f}" if m["tokens_per_second"] > 0 else "—"

        log_table.add_row(
            Text(m["bot_id"], style=f"bold {color}"),
            str(m["message_seq"]),
            Text(ttft_str, style=ttft_color(m["ttft_s"])),
            Text(ttfp_str, style=ttft_color(m["ttfp_s"])),
            Text(tps_str, style=tps_color(m["tokens_per_second"]) if m["tokens_per_second"] > 0 else "dim"),
            str(m["conv_size_tokens"]),
            str(m["completion_tokens"]),
            f"{m['total_duration_s']:.1f}s",
            f"{m['queue_wait_s']:.2f}s",
            m["timestamp"][11:19],
        )

    console.print(log_table)

    # VRAM
    try:
        vram = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used, total = vram.split(", ")
        console.print(f"\n[bold]VRAM:[/] {int(used)/1024:.2f} GB / {int(total)/1024:.2f} GB")
    except Exception:
        pass

    console.print()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CLI Concurrency Benchmark")
    parser.add_argument("-n", "--num-bots", type=int, default=5, help="Number of concurrent bots (default: 5)")
    parser.add_argument("-d", "--duration", type=int, default=120, help="Duration in seconds (default: 120)")
    parser.add_argument("--url", type=str, default=DEFAULT_CONFIG["api_url"], help="API URL")
    parser.add_argument("--model", type=str, default="", help="Model name")
    parser.add_argument("--system-prompt", type=str, default=DEFAULT_CONFIG["system_prompt"], help="System prompt")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    parser.add_argument("--rag-words", type=int, default=0, help="RAG simulation: prepend N random words to each user message (default: 0 = disabled)")
    args = parser.parse_args()

    config = {
        "api_url": args.url,
        "model": args.model,
        "system_prompt": args.system_prompt,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "enable_thinking": args.thinking,
        "rag_words": args.rag_words,
    }

    rag_info = f"  |  [bold]RAG:[/] {args.rag_words} words" if args.rag_words > 0 else ""
    console.print(Panel(
        f"[bold]Bots:[/] {args.num_bots}  |  [bold]Duration:[/] {args.duration}s  |  [bold]URL:[/] {config['api_url']}{rag_info}",
        title="CLI Concurrency Benchmark",
        border_style="blue",
    ))

    # Create bots
    bots = []
    display = BenchDisplay([], args.duration)

    for i in range(args.num_bots):
        bot = Bot(f"bot_{i}", config)
        bots.append(bot)

    display.bots = bots

    # Start bot worker threads
    for bot in bots:
        t = threading.Thread(target=bot_worker, args=(bot, display.on_metric), daemon=True)
        t.start()

    # Autorun worker — mirrors web_conc.py _autorun_worker
    def autorun():
        t_end = time.perf_counter() + args.duration

        while time.perf_counter() < t_end:
            # Each bot gets a different random message
            for bot in bots:
                msg = random.choice(SAMPLE_MESSAGES)
                enqueue_time = time.perf_counter()
                bot.msg_queue.put((msg, enqueue_time))

            # Wait for all bots to finish before next round
            while time.perf_counter() < t_end:
                all_idle = all(b.msg_queue.empty() for b in bots)
                if all_idle:
                    time.sleep(0.3)
                    break
                time.sleep(0.5)

        # Wait for remaining items to drain
        for bot in bots:
            while not bot.msg_queue.empty():
                time.sleep(0.5)
        # Let last generations finish
        time.sleep(2)
        for bot in bots:
            while bot.status == "generating":
                time.sleep(0.5)

        display.finished = True

    autorun_thread = threading.Thread(target=autorun, daemon=True)
    autorun_thread.start()

    # Live display
    try:
        with Live(display.render(), console=console, refresh_per_second=4, screen=True) as live:
            while not display.finished:
                live.update(display.render())
                time.sleep(0.25)
            # Final refresh
            live.update(display.render())
            time.sleep(0.5)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted — printing results so far...[/]")
        display.finished = True

    # Stop bots
    for bot in bots:
        bot.stop()

    # Print final report
    print_final_report(display)


if __name__ == "__main__":
    main()
