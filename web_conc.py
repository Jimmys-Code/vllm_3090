from flask import Flask, Response, request, jsonify
import subprocess
import json
import time
import threading
import queue
import random
import collections
import statistics
import requests
import os
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv(override=True)

app = Flask(__name__)

# ── Global State ──────────────────────────────────────────────────────────────

ASR_FILES = [
    "asr_recordings/6.wav",
    "asr_recordings/slowest.wav",
]
# Pick one file at random at startup — same file used for all turns
ASR_FILE = random.choice(ASR_FILES)
print(f"[web_conc] Selected ASR file: {ASR_FILE}")

config = {
    "api_url": "http://localhost:8001/v1/chat/completions",
    "model": "",
    "system_prompt": "Keep all responses under 2 sentences. Sentences must be short. Long sentences are banned.",
    "temperature": 0.7,
    "max_tokens": 4096,
    "enable_thinking": False,
    "num_bots": 5,
    "rag_enabled": True,
    "rag_tokens_min": 200,
    "rag_tokens_max": 300,
    "sys_padding_enabled": False,
    "sys_padding_min": 500,
    "sys_padding_max": 2000,
    "asr_enabled": True,
    "asr_url": os.getenv("CANARY_URL", "http://localhost:8008/transcribe"),
    "tts_enabled": True,
    "tts_url": os.getenv("ZIPVOICE_URL", "http://127.0.0.1:8007"),
}

bots = {}           # bot_id -> BotState
global_sse = []     # list of queue.Queue, one per connected SSE client
global_sse_lock = threading.Lock()

PUNCTUATION = set(".,;:!?")

# ── RAG simulation word pool ─────────────────────────────────────────────────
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


class BotState:
    def __init__(self, bot_id, sys_padding=""):
        self.bot_id = bot_id
        self.messages = []          # conversation history
        self.msg_queue = queue.Queue()
        self.metrics = []
        self.message_seq = 0
        self.lock = threading.Lock()
        self.thread = None
        self.alive = True
        self.sys_padding = sys_padding  # unique random filler for this bot's system prompt

    def stop(self):
        self.alive = False
        self.msg_queue.put(None)  # sentinel


def broadcast_sse(event):
    """Push an SSE event dict to all connected clients."""
    encoded = f"data: {json.dumps(event)}\n\n"
    with global_sse_lock:
        dead = []
        for i, q in enumerate(global_sse):
            try:
                q.put_nowait(encoded)
            except Exception:
                dead.append(i)
        for i in reversed(dead):
            global_sse.pop(i)


def bot_worker(bot):
    """Dedicated thread per bot. Processes queued messages sequentially."""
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

        # ── ASR Step ──
        t_turn_start = time.perf_counter()
        asr_latency = None
        if config.get("asr_enabled"):
            broadcast_sse({
                "type": "asr_start", "bot_id": bot.bot_id, "seq": seq,
                "file": os.path.basename(ASR_FILE),
            })
            t_asr_start = time.perf_counter()
            try:
                with open(ASR_FILE, 'rb') as af:
                    asr_resp = requests.post(
                        config["asr_url"],
                        files={"file": (os.path.basename(ASR_FILE), af, "audio/wav")},
                        timeout=30
                    )
                asr_latency = time.perf_counter() - t_asr_start
                asr_text = asr_resp.json().get("transcription", "") if asr_resp.status_code == 200 else f"ASR Error {asr_resp.status_code}"
                broadcast_sse({
                    "type": "asr_done", "bot_id": bot.bot_id, "seq": seq,
                    "latency_ms": round(asr_latency * 1000),
                    "transcript": asr_text[:100],
                })
            except Exception as e:
                asr_latency = time.perf_counter() - t_asr_start
                broadcast_sse({
                    "type": "asr_done", "bot_id": bot.bot_id, "seq": seq,
                    "latency_ms": round(asr_latency * 1000),
                    "transcript": f"ASR Error: {e}",
                })

        bot.messages.append({"role": "user", "content": user_text})

        broadcast_sse({
            "type": "user_echo", "bot_id": bot.bot_id,
            "seq": seq, "text": user_text,
            "queue_depth": bot.msg_queue.qsize(),
        })

        # Build API payload
        api_messages = []
        sys_prompt = config.get("system_prompt", "")
        # Append bot's unique padding to simulate per-user system prompt tokens
        if bot.sys_padding:
            sys_prompt = f"{sys_prompt}\n\nUser context:\n{bot.sys_padding}" if sys_prompt else bot.sys_padding
        if sys_prompt:
            api_messages.append({"role": "system", "content": sys_prompt})
        api_messages.extend({"role": m["role"], "content": m["content"]} for m in bot.messages)

        # RAG simulation: prepend random context to the last user message content (not stored in history)
        if config.get("rag_enabled") and api_messages and api_messages[-1]["role"] == "user":
            rag_min = config.get("rag_tokens_min", 500)
            rag_max = config.get("rag_tokens_max", 2000)
            rag_token_count = random.randint(rag_min, rag_max)
            rag_text = generate_rag_context(rag_token_count)
            api_messages[-1] = {
                "role": "user",
                "content": f"Context:\n{rag_text}\n\nQuestion: {api_messages[-1]['content']}",
            }

        payload_dict = {
            "messages": api_messages,
            "max_tokens": config["max_tokens"],
            "temperature": config["temperature"],
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": config["enable_thinking"]},
        }
        if config.get("model"):
            payload_dict["model"] = config["model"]
        payload = json.dumps(payload_dict)

        api_url = config["api_url"]
        curl_args = ["curl", "-s", "-N", api_url,
                     "-H", "Content-Type: application/json",
                     "-d", payload]
        if api_url.startswith("https"):
            curl_args.insert(3, "-k")

        # ── Timing starts NOW (message actually dispatched) ──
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
                            broadcast_sse({
                                "type": "thinking", "bot_id": bot.bot_id,
                                "seq": seq, "text": rc,
                            })

                        c = delta.get("content") or ""
                        if c:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            if t_first_punct is None and any(ch in PUNCTUATION for ch in c):
                                t_first_punct = time.perf_counter()
                            content_text += c
                            broadcast_sse({
                                "type": "content", "bot_id": bot.bot_id,
                                "seq": seq, "text": c,
                            })
                    except (json.JSONDecodeError, KeyError):
                        continue
            proc.wait()
        except Exception as e:
            content_text = f"Error: {e}"
            broadcast_sse({
                "type": "content", "bot_id": bot.bot_id,
                "seq": seq, "text": content_text,
            })

        t_end = time.perf_counter()

        # ── TTS Step: generate first sentence ──
        tts_latency = None
        if config.get("tts_enabled") and content_text.strip():
            # Extract first sentence
            first_sentence = content_text.strip()
            for end_char in '.!?':
                idx = first_sentence.find(end_char)
                if idx != -1:
                    first_sentence = first_sentence[:idx + 1]
                    break

            broadcast_sse({
                "type": "tts_start", "bot_id": bot.bot_id, "seq": seq,
                "text": first_sentence[:80],
            })
            t_tts_start = time.perf_counter()
            try:
                tts_resp = requests.post(
                    f"{config['tts_url']}/synthesize",
                    json={"text": first_sentence},
                    timeout=30
                )
                tts_resp.raise_for_status()
                tts_latency = time.perf_counter() - t_tts_start
                t_turn_end = time.perf_counter()  # Stack ends here — first sentence is audible
                broadcast_sse({
                    "type": "tts_done", "bot_id": bot.bot_id, "seq": seq,
                    "latency_ms": round(tts_latency * 1000),
                    "audio_bytes": len(tts_resp.content),
                })

                # Check for second sentence — background load only, not counted in stack
                remaining_text = content_text.strip()[len(first_sentence):].strip()
                if remaining_text:
                    second_sentence = remaining_text
                    for end_char in '.!?':
                        idx2 = second_sentence.find(end_char)
                        if idx2 != -1:
                            second_sentence = second_sentence[:idx2 + 1]
                            break

                    pause = random.uniform(2.0, 3.0)
                    time.sleep(pause)

                    broadcast_sse({
                        "type": "tts_start", "bot_id": bot.bot_id, "seq": seq,
                        "text": f"(2nd) {second_sentence[:60]}",
                    })
                    t_tts2_start = time.perf_counter()
                    try:
                        tts_resp2 = requests.post(
                            f"{config['tts_url']}/synthesize",
                            json={"text": second_sentence},
                            timeout=30
                        )
                        tts_resp2.raise_for_status()
                        tts2_latency = time.perf_counter() - t_tts2_start
                        # Don't add to tts_latency — only first sentence matters for stack timing
                        broadcast_sse({
                            "type": "tts_done", "bot_id": bot.bot_id, "seq": seq,
                            "latency_ms": round(tts2_latency * 1000),
                            "audio_bytes": len(tts_resp2.content),
                        })
                    except Exception:
                        pass
            except Exception as e:
                tts_latency = time.perf_counter() - t_tts_start
                t_turn_end = time.perf_counter()
                broadcast_sse({
                    "type": "tts_done", "bot_id": bot.bot_id, "seq": seq,
                    "latency_ms": round(tts_latency * 1000),
                    "error": str(e),
                })

        # t_turn_end already set after first TTS completes (or falls through here if no TTS)
        if tts_latency is None:
            t_turn_end = time.perf_counter()

        # ── Compute metrics ──
        ttft = (t_first_token - t_start) if t_first_token else None
        ttfp = (t_first_punct - t_start) if t_first_punct else None
        llm_dur = t_end - t_start
        gen_dur = (t_end - t_first_token) if t_first_token else None
        total_stack = t_turn_end - t_turn_start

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
            "total_duration_s": round(llm_dur, 4),
            "generation_duration_s": round(gen_dur, 4) if gen_dur is not None else None,
            "conv_size_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "tokens_per_second": round(tps, 2),
            "queue_wait_s": round(queue_wait, 4),
            "asr_latency_s": round(asr_latency, 4) if asr_latency is not None else None,
            "tts_latency_s": round(tts_latency, 4) if tts_latency is not None else None,
            "total_stack_s": round(total_stack, 4),
        }

        with bot.lock:
            bot.metrics.append(metric)

        bot.messages.append({"role": "assistant", "content": content_text})

        # Build stats line (plain text fallback)
        parts = []
        if asr_latency is not None:
            parts.append(f"ASR: {asr_latency*1000:.0f}ms")
        if ttft is not None:
            parts.append(f"TTFT: {ttft:.2f}s")
        if ttfp is not None:
            parts.append(f"TTFP: {ttfp:.2f}s")
        if tps > 0:
            parts.append(f"{tps:.1f} tok/s")
        if tts_latency is not None:
            parts.append(f"TTS: {tts_latency*1000:.0f}ms")
        parts.append(f"Stack: {total_stack:.2f}s")
        parts.append(f"Conv:{prompt_tokens} C:{completion_tokens}")

        broadcast_sse({
            "type": "metrics", "bot_id": bot.bot_id,
            "seq": seq, "data": metric,
            "stats_text": " | ".join(parts),
        })
        broadcast_sse({
            "type": "done", "bot_id": bot.bot_id, "seq": seq,
            "queue_depth": bot.msg_queue.qsize(),
        })


def init_bots(n):
    """Stop existing bots and create n new ones."""
    global bots
    for b in bots.values():
        b.stop()
    bots = {}
    for i in range(n):
        bid = f"bot_{i}"
        # Generate unique system prompt padding for this bot
        padding = ""
        if config.get("sys_padding_enabled"):
            pad_min = config.get("sys_padding_min", 500)
            pad_max = config.get("sys_padding_max", 2000)
            pad_count = random.randint(pad_min, pad_max)
            padding = generate_rag_context(pad_count)
        b = BotState(bid, sys_padding=padding)
        b.thread = threading.Thread(target=bot_worker, args=(b,), daemon=True)
        b.thread.start()
        bots[bid] = b


# Auto-resolve model name and start bots
init_bots(config["num_bots"])


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/config", methods=["POST"])
def update_config():
    body = request.json
    old_num = config["num_bots"]
    for k in ("api_url", "model", "system_prompt", "temperature",
              "max_tokens", "enable_thinking", "num_bots",
              "rag_enabled", "rag_tokens_min", "rag_tokens_max",
              "sys_padding_enabled", "sys_padding_min", "sys_padding_max",
              "asr_enabled", "asr_url", "tts_enabled", "tts_url"):
        if k in body:
            config[k] = body[k]
    if config["num_bots"] != old_num:
        init_bots(config["num_bots"])
    return jsonify({"ok": True, "config": config})


@app.route("/api/send", methods=["POST"])
def send_message():
    body = request.json
    text = body.get("message", "").strip()
    targets = body.get("bot_ids", [])
    if not text:
        return jsonify({"error": "empty message"}), 400

    if "all" in targets:
        targets = list(bots.keys())

    enqueue_time = time.perf_counter()
    depths = {}
    for bid in targets:
        if bid in bots:
            bots[bid].msg_queue.put((text, enqueue_time))
            depths[bid] = bots[bid].msg_queue.qsize()

    return jsonify({"queued": True, "queue_depths": depths})


def _staggered_enqueue(text, targets, spread_s):
    """Enqueue a message to each target bot with a random delay within spread_s."""
    delays = {bid: random.uniform(0, spread_s) for bid in targets}
    # Sort by delay so threads sleep in order
    for bid, delay in sorted(delays.items(), key=lambda x: x[1]):
        def _enqueue(b_id=bid, d=delay):
            time.sleep(d)
            if b_id in bots:
                enqueue_time = time.perf_counter()
                bots[b_id].msg_queue.put((text, enqueue_time))
                broadcast_sse({
                    "type": "stagger_sent", "bot_id": b_id,
                    "delay": round(d, 3),
                })
        threading.Thread(target=_enqueue, daemon=True).start()


@app.route("/api/send_staggered", methods=["POST"])
def send_staggered():
    body = request.json
    text = body.get("message", "").strip()
    targets = body.get("bot_ids", [])
    spread_s = body.get("spread_s", 2.0)
    if not text:
        return jsonify({"error": "empty message"}), 400
    if "all" in targets:
        targets = list(bots.keys())
    _staggered_enqueue(text, targets, spread_s)
    return jsonify({"queued": True, "staggered": True, "spread_s": spread_s})


def _temporal_enqueue(text, targets, interval_min, interval_max):
    """Enqueue a message to each bot independently after a random delay in [interval_min, interval_max]."""
    for bid in targets:
        delay = random.uniform(interval_min, interval_max)
        def _send(b_id=bid, d=delay):
            time.sleep(d)
            if b_id in bots:
                enqueue_time = time.perf_counter()
                bots[b_id].msg_queue.put((text, enqueue_time))
                broadcast_sse({
                    "type": "temporal_sent", "bot_id": b_id,
                    "delay": round(d, 3),
                })
        threading.Thread(target=_send, daemon=True).start()


@app.route("/api/send_temporal", methods=["POST"])
def send_temporal():
    body = request.json
    text = body.get("message", "").strip()
    targets = body.get("bot_ids", [])
    interval_min = body.get("interval_min", 3.0)
    interval_max = body.get("interval_max", 7.0)
    if not text:
        return jsonify({"error": "empty message"}), 400
    if "all" in targets:
        targets = list(bots.keys())
    _temporal_enqueue(text, targets, interval_min, interval_max)
    return jsonify({"queued": True, "temporal": True, "interval_min": interval_min, "interval_max": interval_max})


# ── Auto-run state ────────────────────────────────────────────────────────────

autorun_active = False
autorun_lock = threading.Lock()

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


def _autorun_worker(duration_s, spread_s, use_stagger, use_temporal=False, interval_min=3.0, interval_max=7.0):
    """Continuously queue messages to all bots until duration expires or stopped."""
    global autorun_active
    t_end = time.perf_counter() + duration_s
    remaining = duration_s

    broadcast_sse({"type": "autorun_status", "active": True, "remaining": remaining})

    while True:
        with autorun_lock:
            if not autorun_active:
                break
        now = time.perf_counter()
        remaining = t_end - now
        if remaining <= 0:
            break

        # Pick a random message for each bot (different message per bot = more realistic)
        targets = list(bots.keys())
        if not targets:
            break

        if use_temporal:
            # Temporal: each bot independently sends on its own random timer
            # Launch per-bot threads and skip the shared wait loop
            def _bot_temporal_loop(bid, t_end_ts):
                while True:
                    with autorun_lock:
                        if not autorun_active:
                            return
                    if time.perf_counter() >= t_end_ts:
                        return
                    delay = random.uniform(interval_min, interval_max)
                    time.sleep(delay)
                    with autorun_lock:
                        if not autorun_active:
                            return
                    if time.perf_counter() >= t_end_ts:
                        return
                    if bid in bots:
                        msg = random.choice(SAMPLE_MESSAGES)
                        enqueue_time = time.perf_counter()
                        bots[bid].msg_queue.put((msg, enqueue_time))
                        broadcast_sse({
                            "type": "temporal_sent", "bot_id": bid,
                            "delay": round(delay, 3),
                        })

            temporal_threads = []
            for bid in targets:
                t = threading.Thread(target=_bot_temporal_loop, args=(bid, t_end), daemon=True)
                t.start()
                temporal_threads.append(t)
            # Wait for all temporal threads to finish
            for t in temporal_threads:
                t.join()
            break  # Exit the outer while loop — temporal handles its own timing
        elif use_stagger:
            # Staggered: each bot gets a random message at a random time within spread
            for bid in targets:
                msg = random.choice(SAMPLE_MESSAGES)
                delay = random.uniform(0, min(spread_s, remaining))
                def _enqueue(b_id=bid, m=msg, d=delay):
                    time.sleep(d)
                    with autorun_lock:
                        if not autorun_active:
                            return
                    if b_id in bots:
                        enqueue_time = time.perf_counter()
                        bots[b_id].msg_queue.put((m, enqueue_time))
                threading.Thread(target=_enqueue, daemon=True).start()
        else:
            # Immediate: same random message to all bots at once
            msg = random.choice(SAMPLE_MESSAGES)
            enqueue_time = time.perf_counter()
            for bid in targets:
                if bid in bots:
                    bots[bid].msg_queue.put((msg, enqueue_time))

        broadcast_sse({"type": "autorun_status", "active": True, "remaining": round(remaining, 1)})

        # Wait for all bots to finish their current message before queueing the next round
        # Check every 0.5s so we can also respect the timer / stop signal
        while True:
            with autorun_lock:
                if not autorun_active:
                    break
            if time.perf_counter() >= t_end:
                break
            all_idle = all(b.msg_queue.empty() for b in bots.values())
            if all_idle:
                # Small pause to let the last response finish streaming
                time.sleep(0.3)
                break
            time.sleep(0.5)
            broadcast_sse({
                "type": "autorun_status", "active": True,
                "remaining": round(t_end - time.perf_counter(), 1),
            })

    with autorun_lock:
        autorun_active = False
    broadcast_sse({"type": "autorun_status", "active": False, "remaining": 0})


@app.route("/api/autorun/start", methods=["POST"])
def autorun_start():
    global autorun_active
    with autorun_lock:
        if autorun_active:
            return jsonify({"error": "already running"}), 409
        autorun_active = True
    body = request.json
    duration = body.get("duration_s", 60)
    spread = body.get("spread_s", 2.0)
    use_stagger = body.get("stagger", False)
    use_temporal = body.get("temporal", False)
    interval_min = body.get("interval_min", 3.0)
    interval_max = body.get("interval_max", 7.0)
    threading.Thread(
        target=_autorun_worker, args=(duration, spread, use_stagger, use_temporal, interval_min, interval_max), daemon=True
    ).start()
    return jsonify({"ok": True, "duration_s": duration})


@app.route("/api/autorun/stop", methods=["POST"])
def autorun_stop():
    global autorun_active
    with autorun_lock:
        autorun_active = False
    return jsonify({"ok": True})


@app.route("/api/clear", methods=["POST"])
def clear_bot():
    body = request.json
    targets = body.get("bot_ids", [])
    if "all" in targets:
        targets = list(bots.keys())
    for bid in targets:
        if bid in bots:
            b = bots[bid]
            b.messages.clear()
            # Don't reset metrics — keep for analysis
            broadcast_sse({"type": "cleared", "bot_id": bid})
    return jsonify({"ok": True})


@app.route("/api/stream")
def stream():
    """Single multiplexed SSE stream for all bots."""
    q = queue.Queue()
    with global_sse_lock:
        global_sse.append(q)

    def gen():
        try:
            while True:
                try:
                    data = q.get(timeout=25)
                    yield data
                except queue.Empty:
                    yield ": keepalive\n\n"
        except GeneratorExit:
            with global_sse_lock:
                try:
                    global_sse.remove(q)
                except ValueError:
                    pass

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/export")
def export_metrics():
    result = {
        "config": {k: v for k, v in config.items()},
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "bots": {},
        "summary": {},
    }

    all_ttft = []
    all_ttfp = []
    all_tps = []
    all_asr = []
    all_tts = []
    all_stack = []
    all_conv_sizes = []
    total_completion = 0

    for bid, b in bots.items():
        with b.lock:
            m = list(b.metrics)
        result["bots"][bid] = {"total_messages": len(m), "metrics": m}
        for rec in m:
            if rec["ttft_s"] is not None:
                all_ttft.append(rec["ttft_s"])
            if rec["ttfp_s"] is not None:
                all_ttfp.append(rec["ttfp_s"])
            if rec["tokens_per_second"] > 0:
                all_tps.append(rec["tokens_per_second"])
            if rec.get("asr_latency_s") is not None:
                all_asr.append(rec["asr_latency_s"])
            if rec.get("tts_latency_s") is not None:
                all_tts.append(rec["tts_latency_s"])
            if rec.get("total_stack_s") is not None:
                all_stack.append(rec["total_stack_s"])
            all_conv_sizes.append(rec["conv_size_tokens"])
            total_completion += rec["completion_tokens"]

    def summarize(vals, name):
        if not vals:
            return {}
        s = {
            f"{name}_avg": round(statistics.mean(vals), 4),
            f"{name}_min": round(min(vals), 4),
            f"{name}_max": round(max(vals), 4),
        }
        if len(vals) >= 2:
            s[f"{name}_p50"] = round(statistics.median(vals), 4)
        if len(vals) >= 20:
            q = statistics.quantiles(vals, n=20)
            s[f"{name}_p95"] = round(q[-1], 4)
        return s

    summary = {}
    summary.update(summarize(all_ttft, "ttft"))
    summary.update(summarize(all_ttfp, "ttfp"))
    summary.update(summarize(all_tps, "tps"))
    summary.update(summarize(all_asr, "asr"))
    summary.update(summarize(all_tts, "tts"))
    summary.update(summarize(all_stack, "stack"))
    summary["max_conv_size_tokens"] = max(all_conv_sizes) if all_conv_sizes else 0
    summary["total_completion_tokens"] = total_completion
    result["summary"] = summary

    return jsonify(result)


@app.route("/api/reset", methods=["POST"])
def reset_all():
    """Full reset: clear history + metrics, reinitialize bots."""
    init_bots(config["num_bots"])
    return jsonify({"ok": True})


@app.route("/")
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLM Concurrency Bench</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#09090b;color:#d4d4d4;height:100vh;display:flex;flex-direction:column;overflow:hidden}

/* ── Tab Bar ── */
#tab-bar{display:flex;background:#111;border-bottom:1px solid #222;flex-shrink:0}
.tab{padding:10px 24px;font-size:13px;font-weight:600;color:#666;cursor:pointer;border-bottom:2px solid transparent;transition:.15s}
.tab:hover{color:#aaa}
.tab.active{color:#fff;border-bottom-color:#fff}

/* ── Panels ── */
.panel{display:none;flex:1;overflow:hidden}
.panel.active{display:flex}

/* ── Sidebar ── */
#sidebar{width:280px;background:#0f0f0f;padding:20px;border-right:1px solid #1a1a1a;flex-shrink:0;display:flex;flex-direction:column;gap:14px;overflow-y:auto}
#sidebar h2{color:#fff;font-size:16px;letter-spacing:-.3px}
#sidebar label{display:block;font-size:12px;color:#666;margin-bottom:3px;text-transform:uppercase;letter-spacing:.5px}
#sidebar input[type=text],#sidebar textarea{width:100%;background:#141414;border:1px solid #222;color:#d4d4d4;padding:8px 10px;border-radius:6px;font-size:13px;font-family:inherit}
#sidebar textarea{resize:vertical;min-height:60px}
#sidebar input[type=range]{width:100%;accent-color:#fff}
#sidebar input[type=number]{width:70px;background:#141414;border:1px solid #222;color:#d4d4d4;padding:6px 8px;border-radius:6px;font-size:13px;text-align:center}
.toggle-row{display:flex;align-items:center;justify-content:space-between}
.toggle{position:relative;width:40px;height:22px;flex-shrink:0}
.toggle input{opacity:0;width:0;height:0}
.toggle .sl{position:absolute;inset:0;background:#333;border-radius:11px;cursor:pointer;transition:.2s}
.toggle .sl:before{content:'';position:absolute;width:16px;height:16px;left:3px;bottom:3px;background:#888;border-radius:50%;transition:.2s}
.toggle input:checked+.sl{background:#fff}
.toggle input:checked+.sl:before{transform:translateX(18px);background:#000}
.sidebar-btn{width:100%;padding:8px;background:#161616;border:1px solid #222;color:#999;border-radius:6px;cursor:pointer;font-size:13px;transition:.15s}
.sidebar-btn:hover{background:#1e1e1e;color:#fff}
.sidebar-btn.danger{border-color:#331111}
.sidebar-btn.danger:hover{background:#221111;color:#f55}
.section-lbl{font-size:10px;color:#444;text-transform:uppercase;letter-spacing:1.2px;margin-top:4px}

/* ── Chat Panel ── */
#chat-panel{flex:1;display:flex;flex-direction:column;min-width:0}
#bot-grid{flex:1;display:grid;gap:0;overflow:hidden}
.bot-col{display:flex;flex-direction:column;min-width:0;border-right:1px solid #1a1a1a;overflow:hidden}
.bot-col:last-child{border-right:none}
.bot-hdr{padding:8px 14px;background:#0d0d0d;border-bottom:1px solid #1a1a1a;display:flex;justify-content:space-between;align-items:center;flex-shrink:0}
.bot-hdr h3{font-size:13px;font-weight:700}
.bot-badge{font-size:10px;padding:2px 8px;border-radius:8px;background:#141414;border:1px solid #222;color:#666}
.bot-badge span{color:#aaa;font-weight:600}
.bot-msgs{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:8px}
.msg{max-width:92%;padding:8px 12px;border-radius:8px;line-height:1.5;word-wrap:break-word;white-space:pre-wrap;font-size:13px}
.msg.user{align-self:flex-end;background:#161616;border:1px solid #262626}
.msg.assistant{align-self:flex-start;background:#111;border:1px solid #1a1a1a}
.msg .thinking{background:#0a0a0a;border:1px solid #1e1e1e;border-radius:6px;padding:8px;margin-bottom:6px;font-size:12px;color:#555}
.msg .thinking summary{cursor:pointer;color:#777;font-weight:600;font-size:11px;text-transform:uppercase}
.msg .stats-line{font-size:10px;color:#444;margin-top:6px}
.msg .content p{margin:.4em 0}.msg .content p:first-child{margin-top:0}.msg .content p:last-child{margin-bottom:0}
.msg .content code{background:#141414;padding:1px 4px;border-radius:3px;font-size:12px}
.msg .content pre{background:#0a0a0a;padding:10px;border-radius:5px;overflow-x:auto;margin:6px 0;border:1px solid #1a1a1a}
.msg .content pre code{background:none;padding:0}
.cursor{animation:blink .8s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0}}
#input-bar{padding:10px 14px;background:#0d0d0d;border-top:1px solid #1a1a1a;display:flex;gap:8px;align-items:flex-end;flex-shrink:0}
#input-bar textarea{flex:1;background:#141414;border:1px solid #222;color:#d4d4d4;padding:9px 12px;border-radius:8px;font-size:13px;font-family:inherit;resize:none;min-height:40px;max-height:120px}
#input-bar select{background:#141414;border:1px solid #222;color:#d4d4d4;padding:8px;border-radius:8px;font-size:12px}
.send-btn{padding:9px 16px;border:none;border-radius:8px;cursor:pointer;font-size:12px;font-weight:600;white-space:nowrap}
.send-btn:disabled{opacity:.3;cursor:not-allowed}
.send-btn.primary{background:#fff;color:#000}
.send-btn.primary:hover:not(:disabled){background:#ddd}

/* ── Stats Panel ── */
#stats-panel{flex-direction:column;padding:20px;overflow-y:auto;gap:20px}
#stats-summary{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px}
.stat-card{background:#111;border:1px solid #1a1a1a;border-radius:8px;padding:14px}
.stat-card .label{font-size:10px;color:#555;text-transform:uppercase;letter-spacing:.8px}
.stat-card .value{font-size:22px;font-weight:700;color:#fff;margin-top:4px}
.stat-card .sub{font-size:11px;color:#444;margin-top:2px}
#stats-table-wrap{overflow-x:auto}
#stats-table{width:100%;border-collapse:collapse;font-size:12px}
#stats-table th{text-align:left;padding:8px 10px;color:#555;border-bottom:1px solid #1a1a1a;font-weight:600;text-transform:uppercase;font-size:10px;letter-spacing:.5px;position:sticky;top:0;background:#09090b}
#stats-table td{padding:7px 10px;border-bottom:1px solid #111;color:#999;font-variant-numeric:tabular-nums}
#stats-table tr:hover td{background:#0d0d0d;color:#ccc}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}

/* ── Timeline Charts ── */
.timeline-chart{position:relative;height:180px;background:#0d0d0d;border:1px solid #1a1a1a;border-radius:8px;overflow:hidden;margin-bottom:6px}
.timeline-chart canvas{width:100%;height:100%}
.chart-tooltip-el{position:absolute;pointer-events:none;background:#1a1a1a;border:1px solid #333;border-radius:6px;padding:8px 12px;font-size:11px;color:#ccc;line-height:1.6;display:none;z-index:10;white-space:nowrap}
.full-chart-panel{background:#0a0a0a;border:1px solid #1a1a1a;border-radius:6px}

.export-row{display:flex;gap:8px;justify-content:flex-end}

/* ── TTFT Color Coding ── */
.msg.assistant.ttft-green{border-left:3px solid #22c55e}
.msg.assistant.ttft-green .stats-line{color:#22c55e}
.msg.assistant.ttft-yellow{border-left:3px solid #eab308}
.msg.assistant.ttft-yellow .stats-line{color:#eab308}
.msg.assistant.ttft-orange{border-left:3px solid #f97316}
.msg.assistant.ttft-orange .stats-line{color:#f97316}
.msg.assistant.ttft-red{border-left:3px solid #ef4444}
.msg.assistant.ttft-red .stats-line{color:#ef4444}

/* ── Threshold inputs ── */
.threshold-row{display:flex;gap:6px;align-items:center}
.threshold-row input{width:58px;background:#141414;border:1px solid #222;color:#d4d4d4;padding:4px 6px;border-radius:4px;font-size:12px;text-align:center}
.threshold-row .swatch{width:10px;height:10px;border-radius:2px;flex-shrink:0}

/* Stats table coloring */
#stats-table td.ttft-green{color:#22c55e}
#stats-table td.ttft-yellow{color:#eab308}
#stats-table td.ttft-orange{color:#f97316}
#stats-table td.ttft-red{color:#ef4444}
</style>
</head>
<body>

<div id="tab-bar">
  <div class="tab active" onclick="switchTab('chat')">Chat</div>
  <div class="tab" onclick="switchTab('stats')">Stats</div>
  <div class="tab" onclick="switchTab('chart')">Chart</div>
</div>

<!-- ── Chat Tab ── -->
<div class="panel active" id="chat-tab" style="flex-direction:row">
  <div id="sidebar">
    <h2>Concurrency Bench</h2>

    <div class="section-lbl">Endpoint</div>
    <div>
      <label>API URL</label>
      <input type="text" id="cfgUrl" value="http://localhost:8001/v1/chat/completions">
    </div>
    <div>
      <label>Model</label>
      <input type="text" id="cfgModel" value="">
    </div>

    <div class="section-lbl">System Prompt</div>
    <textarea id="cfgSysPrompt" rows="3">Keep all responses under 2 sentences. Sentences must be short. Long sentences are banned.</textarea>

    <div class="section-lbl">Parameters</div>
    <div>
      <label>Temperature: <span id="tempVal">0.70</span></label>
      <input type="range" id="cfgTemp" min="0" max="2" step="0.05" value="0.7"
             oninput="document.getElementById('tempVal').textContent=parseFloat(this.value).toFixed(2)">
    </div>
    <div>
      <label>Max Tokens: <span id="maxTokVal">4096</span></label>
      <input type="range" id="cfgMaxTok" min="256" max="16384" step="256" value="4096"
             oninput="document.getElementById('maxTokVal').textContent=this.value">
    </div>
    <div class="toggle-row">
      <label>Enable Thinking</label>
      <label class="toggle"><input type="checkbox" id="cfgThinking"><span class="sl"></span></label>
    </div>

    <div class="section-lbl">Bots</div>
    <div>
      <label>Number of Bots</label>
      <input type="number" id="cfgBots" min="1" max="64" value="5">
    </div>

    <div class="section-lbl">RAG Simulation</div>
    <div class="toggle-row">
      <label>RAG Mode</label>
      <label class="toggle"><input type="checkbox" id="cfgRag" checked><span class="sl"></span></label>
    </div>
    <div>
      <label>Min Tokens: <span id="ragMinVal">200</span></label>
      <input type="range" id="cfgRagMin" min="100" max="8000" step="100" value="200"
             oninput="document.getElementById('ragMinVal').textContent=this.value;if(parseInt(this.value)>parseInt(document.getElementById('cfgRagMax').value)){document.getElementById('cfgRagMax').value=this.value;document.getElementById('ragMaxVal').textContent=this.value}">
    </div>
    <div>
      <label>Max Tokens: <span id="ragMaxVal">300</span></label>
      <input type="range" id="cfgRagMax" min="100" max="8000" step="100" value="300"
             oninput="document.getElementById('ragMaxVal').textContent=this.value;if(parseInt(this.value)<parseInt(document.getElementById('cfgRagMin').value)){document.getElementById('cfgRagMin').value=this.value;document.getElementById('ragMinVal').textContent=this.value}">
    </div>

    <div class="section-lbl">System Prompt Padding</div>
    <div class="toggle-row">
      <label>Unique Sys Prompts</label>
      <label class="toggle"><input type="checkbox" id="cfgSysPad"><span class="sl"></span></label>
    </div>
    <div>
      <label>Min Tokens: <span id="sysPadMinVal">500</span></label>
      <input type="range" id="cfgSysPadMin" min="100" max="8000" step="100" value="500"
             oninput="document.getElementById('sysPadMinVal').textContent=this.value;if(parseInt(this.value)>parseInt(document.getElementById('cfgSysPadMax').value)){document.getElementById('cfgSysPadMax').value=this.value;document.getElementById('sysPadMaxVal').textContent=this.value}">
    </div>
    <div>
      <label>Max Tokens: <span id="sysPadMaxVal">2000</span></label>
      <input type="range" id="cfgSysPadMax" min="100" max="8000" step="100" value="2000"
             oninput="document.getElementById('sysPadMaxVal').textContent=this.value;if(parseInt(this.value)<parseInt(document.getElementById('cfgSysPadMin').value)){document.getElementById('cfgSysPadMin').value=this.value;document.getElementById('sysPadMinVal').textContent=this.value}">
    </div>

    <div class="section-lbl">Full Stack (ASR + TTS)</div>
    <div class="toggle-row">
      <label>ASR (Transcribe)</label>
      <label class="toggle"><input type="checkbox" id="cfgAsr" checked><span class="sl"></span></label>
    </div>
    <div>
      <label>ASR URL</label>
      <input type="text" id="cfgAsrUrl" value="http://localhost:8008/transcribe">
    </div>
    <div class="toggle-row">
      <label>TTS (ZipVoice)</label>
      <label class="toggle"><input type="checkbox" id="cfgTts" checked><span class="sl"></span></label>
    </div>
    <div>
      <label>TTS URL</label>
      <input type="text" id="cfgTtsUrl" value="http://127.0.0.1:8007">
    </div>

    <div class="section-lbl">Stagger</div>
    <div>
      <label>Spread (seconds): <span id="spreadVal">5.0</span></label>
      <input type="range" id="cfgSpread" min="0" max="10" step="0.1" value="5"
             oninput="document.getElementById('spreadVal').textContent=parseFloat(this.value).toFixed(1)">
    </div>
    <div class="toggle-row">
      <label>Stagger Mode</label>
      <label class="toggle"><input type="checkbox" id="cfgStagger"><span class="sl"></span></label>
    </div>

    <div class="section-lbl">Temporal</div>
    <div class="toggle-row">
      <label>Temporal Mode</label>
      <label class="toggle"><input type="checkbox" id="cfgTemporal" checked><span class="sl"></span></label>
    </div>
    <div>
      <label>Min Interval (s): <span id="temporalMinVal">3.0</span></label>
      <input type="range" id="cfgTemporalMin" min="0.5" max="30" step="0.5" value="3"
             oninput="document.getElementById('temporalMinVal').textContent=parseFloat(this.value).toFixed(1);if(parseFloat(this.value)>parseFloat(document.getElementById('cfgTemporalMax').value)){document.getElementById('cfgTemporalMax').value=this.value;document.getElementById('temporalMaxVal').textContent=parseFloat(this.value).toFixed(1)}">
    </div>
    <div>
      <label>Max Interval (s): <span id="temporalMaxVal">7.0</span></label>
      <input type="range" id="cfgTemporalMax" min="0.5" max="30" step="0.5" value="7"
             oninput="document.getElementById('temporalMaxVal').textContent=parseFloat(this.value).toFixed(1);if(parseFloat(this.value)<parseFloat(document.getElementById('cfgTemporalMin').value)){document.getElementById('cfgTemporalMin').value=this.value;document.getElementById('temporalMinVal').textContent=parseFloat(this.value).toFixed(1)}">
    </div>

    <div class="section-lbl">TTFT Thresholds (ms)</div>
    <div class="threshold-row">
      <div class="swatch" style="background:#22c55e"></div>
      <label style="margin:0;flex:1">Green &lt;</label>
      <input type="number" id="thGreen" value="300" min="0" step="50">
    </div>
    <div class="threshold-row">
      <div class="swatch" style="background:#eab308"></div>
      <label style="margin:0;flex:1">Yellow &lt;</label>
      <input type="number" id="thYellow" value="600" min="0" step="50">
    </div>
    <div class="threshold-row">
      <div class="swatch" style="background:#f97316"></div>
      <label style="margin:0;flex:1">Orange &lt;</label>
      <input type="number" id="thOrange" value="1000" min="0" step="50">
    </div>
    <div class="threshold-row">
      <div class="swatch" style="background:#ef4444"></div>
      <label style="margin:0;flex:1">Red &ge;</label>
      <span style="font-size:12px;color:#666">above orange</span>
    </div>

    <div class="section-lbl">Auto-Run</div>
    <div>
      <label>Duration (seconds): <span id="autorunDurVal">120</span></label>
      <input type="range" id="cfgAutorunDur" min="10" max="600" step="10" value="120"
             oninput="document.getElementById('autorunDurVal').textContent=this.value">
    </div>
    <div style="display:flex;gap:6px">
      <button class="sidebar-btn" id="autorunStartBtn" onclick="startAutorun()" style="flex:1;background:#0f2a0f;border-color:#1a3a1a;color:#22c55e">Start</button>
      <button class="sidebar-btn" id="autorunStopBtn" onclick="stopAutorun()" style="flex:1" disabled>Stop</button>
    </div>
    <div id="autorunStatus" style="font-size:11px;color:#555;text-align:center"></div>

    <button class="sidebar-btn" onclick="applyConfig()">Apply Config</button>
    <button class="sidebar-btn danger" onclick="resetAll()">Reset All</button>
  </div>

  <div id="chat-panel">
    <div id="bot-grid"></div>
    <div id="input-bar">
      <textarea id="userInput" placeholder="Send a message..." rows="1"
                onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMsg()}"></textarea>
      <select id="targetSelect"></select>
      <button class="send-btn primary" id="sendBtn" onclick="sendMsg()">Send</button>
    </div>
  </div>
</div>

<!-- ── Stats Tab ── -->
<div class="panel" id="stats-tab">
  <div id="stats-panel">
    <div class="export-row">
      <button class="sidebar-btn" onclick="exportJSON()" style="width:auto;padding:8px 20px">Export JSON</button>
    </div>
    <div id="stats-summary"></div>
    <div class="section-lbl" style="margin-top:8px">Latency Timelines</div>
    <div class="timeline-chart"><canvas id="asr-timeline-canvas"></canvas></div>
    <div class="timeline-chart"><canvas id="llm-timeline-canvas"></canvas></div>
    <div class="timeline-chart"><canvas id="tts-timeline-canvas"></canvas></div>
    <div class="section-lbl" style="margin-top:8px">Message Log</div>
    <div id="stats-table-wrap">
      <table id="stats-table">
        <thead><tr>
          <th>Bot</th><th>Seq</th><th>ASR</th><th>TTFT</th><th>TTFP</th><th>Tok/s</th><th>TTS</th><th>Stack</th>
          <th>Conv Size</th><th>Completion</th>
          <th>Duration</th><th>Time</th>
        </tr></thead>
        <tbody id="stats-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<!-- ── Chart Tab ── -->
<div class="panel" id="chart-tab" style="flex-direction:column">
  <div style="padding:8px 16px;display:flex;gap:12px;align-items:center;background:#0d0d0d;border-bottom:1px solid #1a1a1a;flex-shrink:0">
    <span style="font-size:12px;color:#666">Scroll to zoom, drag to pan</span>
    <button class="sidebar-btn" onclick="chartResetZoom()" style="width:auto;padding:5px 14px">Reset Zoom</button>
    <span style="font-size:12px;color:#666;margin-left:12px">LLM metric:</span>
    <select id="llmMetricSelect" style="background:#141414;border:1px solid #222;color:#d4d4d4;padding:5px 8px;border-radius:6px;font-size:12px" onchange="drawFullChart()">
      <option value="ttft_s">Time to First Token</option>
      <option value="ttfp_s">Time to First Punctuation</option>
    </select>
  </div>
  <div style="flex:1;display:flex;flex-direction:column;gap:4px;padding:4px;overflow:hidden">
    <div class="full-chart-panel" style="flex:1;position:relative;overflow:hidden">
      <canvas id="full-chart-asr" style="width:100%;height:100%"></canvas>
      <div class="chart-tooltip-el"></div>
    </div>
    <div class="full-chart-panel" style="flex:1;position:relative;overflow:hidden">
      <canvas id="full-chart-llm" style="width:100%;height:100%"></canvas>
      <div class="chart-tooltip-el"></div>
    </div>
    <div class="full-chart-panel" style="flex:1;position:relative;overflow:hidden">
      <canvas id="full-chart-tts" style="width:100%;height:100%"></canvas>
      <div class="chart-tooltip-el"></div>
    </div>
  </div>
</div>

<script>
// ── State ──
const BOT_COLORS = ['#3b82f6','#8b5cf6','#ef4444','#22c55e','#f59e0b','#06b6d4','#ec4899','#84cc16',
                     '#f97316','#6366f1','#14b8a6','#e11d48','#a855f7','#0ea5e9','#eab308','#10b981'];
let numBots = 5;
let botState = {};   // bot_id -> {msgs: DOM[], seqData: {}}
let allMetrics = [];
let evtSource = null;

function getTTFTThresholds() {
  return {
    green: parseInt(document.getElementById('thGreen').value) || 300,
    yellow: parseInt(document.getElementById('thYellow').value) || 600,
    orange: parseInt(document.getElementById('thOrange').value) || 1000,
  };
}

function ttftColorClass(ttft_s) {
  if (ttft_s === null || ttft_s === undefined) return '';
  const ms = ttft_s * 1000;
  const th = getTTFTThresholds();
  if (ms < th.green) return 'ttft-green';
  if (ms < th.yellow) return 'ttft-yellow';
  if (ms < th.orange) return 'ttft-orange';
  return 'ttft-red';
}

const TTFT_COLOR_MAP = {'ttft-green':'#22c55e','ttft-yellow':'#eab308','ttft-orange':'#f97316','ttft-red':'#ef4444'};
function ttftDotColor(ttft_s) {
  const cls = ttftColorClass(ttft_s);
  return TTFT_COLOR_MAP[cls] || '#666';
}

function switchTab(tab) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  const tabs = document.querySelectorAll('.tab');
  if (tab === 'chat') {
    tabs[0].classList.add('active');
    document.getElementById('chat-tab').classList.add('active');
  } else if (tab === 'stats') {
    tabs[1].classList.add('active');
    document.getElementById('stats-tab').classList.add('active');
    refreshStats();
  } else if (tab === 'chart') {
    tabs[2].classList.add('active');
    document.getElementById('chart-tab').classList.add('active');
    drawFullChart();
  }
}

function escHtml(s) { const d=document.createElement('div');d.textContent=s;return d.innerHTML; }
function renderMd(t) { try{return marked.parse(t)}catch(e){return escHtml(t)} }

// ── Build Bot Grid ──
function buildGrid(n) {
  numBots = n;
  botState = {};
  const grid = document.getElementById('bot-grid');
  grid.innerHTML = '';
  const cols = n <= 2 ? n : n <= 4 ? 2 : n <= 6 ? 3 : 4;
  grid.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
  grid.style.gridAutoRows = '1fr';

  const sel = document.getElementById('targetSelect');
  sel.innerHTML = '<option value="all">All Bots</option>';

  for (let i = 0; i < n; i++) {
    const bid = `bot_${i}`;
    const color = BOT_COLORS[i % BOT_COLORS.length];

    const col = document.createElement('div');
    col.className = 'bot-col';
    col.innerHTML = `
      <div class="bot-hdr">
        <h3 style="color:${color}"><span class="dot" style="background:${color}"></span>Bot ${i}</h3>
        <div class="bot-badge">Q:<span id="q_${bid}">0</span> | Conv:<span id="conv_${bid}">0</span></div>
      </div>
      <div class="bot-msgs" id="msgs_${bid}"></div>`;
    grid.appendChild(col);

    sel.innerHTML += `<option value="${bid}">Bot ${i}</option>`;
    botState[bid] = { color, seqData: {} };
  }
}

// ── SSE ──
function connectSSE() {
  if (evtSource) evtSource.close();
  evtSource = new EventSource('/api/stream');
  evtSource.onmessage = (e) => {
    const evt = JSON.parse(e.data);
    handleSSE(evt);
  };
}

function handleSSE(evt) {
  // Global events (no bot_id)
  if (evt.type === 'autorun_status') {
    const statusEl = document.getElementById('autorunStatus');
    const startBtn = document.getElementById('autorunStartBtn');
    const stopBtn = document.getElementById('autorunStopBtn');
    if (evt.active) {
      statusEl.textContent = `Running... ${Math.ceil(evt.remaining)}s remaining`;
      statusEl.style.color = '#22c55e';
      startBtn.disabled = true;
      stopBtn.disabled = false;
    } else {
      statusEl.textContent = 'Finished';
      statusEl.style.color = '#555';
      startBtn.disabled = false;
      stopBtn.disabled = true;
      setTimeout(() => { statusEl.textContent = ''; }, 3000);
    }
    return;
  }

  const bid = evt.bot_id;
  if (!bid || !botState[bid]) return;
  const bs = botState[bid];
  const container = document.getElementById('msgs_' + bid);
  if (!container) return;

  if (evt.type === 'asr_start') {
    const d = document.createElement('div');
    d.className = 'msg user';
    d.style.opacity = '0.5';
    d.style.borderLeft = '3px solid #06b6d4';
    d.id = `asr_${bid}_${evt.seq}`;
    d.innerHTML = '<div class="content" style="color:#06b6d4;font-size:11px">Transcribing ' + escHtml(evt.file) + '...</div>';
    container.appendChild(d);
    container.scrollTop = container.scrollHeight;
  }

  else if (evt.type === 'asr_done') {
    const el = document.getElementById(`asr_${bid}_${evt.seq}`);
    if (el) {
      el.style.opacity = '1';
      el.innerHTML = '<div class="content" style="font-size:11px"><span style="color:#06b6d4">ASR ' + evt.latency_ms + 'ms</span> &mdash; ' + escHtml(evt.transcript) + '</div>';
    }
  }

  else if (evt.type === 'tts_start') {
    // Show TTS activity inline after the assistant message
    const respEl = document.getElementById(`resp_${bid}_${evt.seq}`);
    if (respEl) {
      let ttsEl = document.getElementById(`tts_${bid}_${evt.seq}`);
      if (!ttsEl) {
        ttsEl = document.createElement('div');
        ttsEl.id = `tts_${bid}_${evt.seq}`;
        ttsEl.style.cssText = 'font-size:10px;color:#a855f7;margin-top:4px';
        respEl.appendChild(ttsEl);
      }
      ttsEl.textContent = 'Generating TTS: ' + evt.text + '...';
    }
  }

  else if (evt.type === 'tts_done') {
    const ttsEl = document.getElementById(`tts_${bid}_${evt.seq}`);
    if (ttsEl) {
      const prev = ttsEl.textContent;
      ttsEl.innerHTML = (prev.includes('TTS:') ? ttsEl.innerHTML + ' | ' : '') +
        '<span style="color:#a855f7">TTS ' + evt.latency_ms + 'ms</span>' +
        (evt.audio_bytes ? ' (' + (evt.audio_bytes/1024).toFixed(0) + 'KB)' : '') +
        (evt.error ? ' <span style="color:#ef4444">' + escHtml(evt.error) + '</span>' : '');
    }
  }

  else if (evt.type === 'user_echo') {
    // User message bubble
    const d = document.createElement('div');
    d.className = 'msg user';
    d.innerHTML = '<div class="content">' + renderMd(evt.text) + '</div>';
    container.appendChild(d);
    // Prep assistant bubble
    const ad = document.createElement('div');
    ad.className = 'msg assistant';
    ad.id = `resp_${bid}_${evt.seq}`;
    const thk = document.createElement('details');
    thk.className = 'thinking';
    thk.style.display = 'none';
    thk.innerHTML = '<summary>Thinking</summary>';
    const thkC = document.createElement('div');
    thk.appendChild(thkC);
    ad.appendChild(thk);
    const cd = document.createElement('div');
    cd.className = 'content';
    cd.innerHTML = '<span class="cursor">\u258c</span>';
    ad.appendChild(cd);
    const st = document.createElement('div');
    st.className = 'stats-line';
    ad.appendChild(st);
    container.appendChild(ad);
    bs.seqData[evt.seq] = { thinkingEl: thk, thinkingContent: thkC, contentEl: cd, statsEl: st, thinkText: '', contentText: '' };
    container.scrollTop = container.scrollHeight;
    updateQueueBadge(bid, evt.queue_depth);
  }

  else if (evt.type === 'thinking') {
    const sd = bs.seqData[evt.seq];
    if (!sd) return;
    sd.thinkText += evt.text;
    sd.thinkingEl.style.display = '';
    sd.thinkingEl.open = true;
    sd.thinkingContent.innerHTML = renderMd(sd.thinkText) + '<span class="cursor">\u258c</span>';
    container.scrollTop = container.scrollHeight;
  }

  else if (evt.type === 'content') {
    const sd = bs.seqData[evt.seq];
    if (!sd) return;
    if (sd.thinkingEl.open) {
      sd.thinkingEl.open = false;
      sd.thinkingContent.innerHTML = renderMd(sd.thinkText);
    }
    sd.contentText += evt.text;
    sd.contentEl.innerHTML = renderMd(sd.contentText) + '<span class="cursor">\u258c</span>';
    container.scrollTop = container.scrollHeight;
  }

  else if (evt.type === 'metrics') {
    const sd = bs.seqData[evt.seq];
    if (sd) {
      sd.contentEl.innerHTML = renderMd(sd.contentText || '*(empty)*');
      if (!sd.thinkText) sd.thinkingEl.style.display = 'none';
      else sd.thinkingContent.innerHTML = renderMd(sd.thinkText);
      // Color-coded stats line
      const d = evt.data;
      let statsHtml = '';
      if (d.asr_latency_s != null) {
        const ms = d.asr_latency_s * 1000;
        const c = ms < 200 ? '#22c55e' : ms < 400 ? '#eab308' : '#ef4444';
        statsHtml += `<span style="color:${c}">ASR: ${ms.toFixed(0)}ms</span> | `;
      }
      if (d.ttft_s != null) {
        const ms = d.ttft_s * 1000;
        const c = ms < 300 ? '#22c55e' : ms < 600 ? '#eab308' : ms < 1000 ? '#f97316' : '#ef4444';
        statsHtml += `<span style="color:${c}">TTFT: ${d.ttft_s.toFixed(2)}s</span> | `;
      }
      if (d.ttfp_s != null) {
        const ms = d.ttfp_s * 1000;
        const c = ms < 500 ? '#22c55e' : ms < 800 ? '#eab308' : '#ef4444';
        statsHtml += `<span style="color:${c}">TTFP: ${d.ttfp_s.toFixed(2)}s</span> | `;
      }
      if (d.tokens_per_second > 0) {
        const c = d.tokens_per_second > 40 ? '#22c55e' : d.tokens_per_second > 25 ? '#eab308' : '#ef4444';
        statsHtml += `<span style="color:${c}">${d.tokens_per_second.toFixed(1)} tok/s</span> | `;
      }
      if (d.tts_latency_s != null) {
        const ms = d.tts_latency_s * 1000;
        const c = ms < 400 ? '#22c55e' : ms < 800 ? '#eab308' : '#ef4444';
        statsHtml += `<span style="color:${c}">TTS: ${ms.toFixed(0)}ms</span> | `;
      }
      if (d.total_stack_s != null) {
        const c = d.total_stack_s < 2 ? '#22c55e' : d.total_stack_s < 4 ? '#eab308' : '#ef4444';
        statsHtml += `<span style="color:${c}">Stack: ${d.total_stack_s.toFixed(2)}s</span> | `;
      }
      statsHtml += `Conv:${d.conv_size_tokens} C:${d.completion_tokens}`;
      sd.statsEl.innerHTML = statsHtml;
      // Color-code the completed message by TTFT
      const msgEl = document.getElementById(`resp_${bid}_${evt.seq}`);
      if (msgEl) {
        const cls = ttftColorClass(evt.data.ttft_s);
        if (cls) msgEl.classList.add(cls);
      }
    }
    allMetrics.push(evt.data);
    // Live-refresh stats/chart if visible
    scheduleLiveRefresh();
    // Update conversation size badge
    const convEl = document.getElementById('conv_' + bid);
    if (convEl) convEl.textContent = (evt.data.conv_size_tokens || 0).toLocaleString();
  }

  else if (evt.type === 'done') {
    updateQueueBadge(bid, evt.queue_depth);
  }

  else if (evt.type === 'cleared') {
    container.innerHTML = '';
    bs.seqData = {};
  }
}

function updateQueueBadge(bid, depth) {
  const el = document.getElementById('q_' + bid);
  if (el) el.textContent = depth || 0;
}

// ── Actions ──
async function applyConfig() {
  const body = {
    api_url: document.getElementById('cfgUrl').value,
    model: document.getElementById('cfgModel').value,
    system_prompt: document.getElementById('cfgSysPrompt').value,
    temperature: parseFloat(document.getElementById('cfgTemp').value),
    max_tokens: parseInt(document.getElementById('cfgMaxTok').value),
    enable_thinking: document.getElementById('cfgThinking').checked,
    num_bots: parseInt(document.getElementById('cfgBots').value),
    rag_enabled: document.getElementById('cfgRag').checked,
    rag_tokens_min: parseInt(document.getElementById('cfgRagMin').value),
    rag_tokens_max: parseInt(document.getElementById('cfgRagMax').value),
    sys_padding_enabled: document.getElementById('cfgSysPad').checked,
    sys_padding_min: parseInt(document.getElementById('cfgSysPadMin').value),
    sys_padding_max: parseInt(document.getElementById('cfgSysPadMax').value),
    asr_enabled: document.getElementById('cfgAsr').checked,
    asr_url: document.getElementById('cfgAsrUrl').value,
    tts_enabled: document.getElementById('cfgTts').checked,
    tts_url: document.getElementById('cfgTtsUrl').value,
  };
  const r = await fetch('/api/config', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const d = await r.json();
  if (d.ok) {
    allMetrics = [];
    buildGrid(d.config.num_bots);
    connectSSE();
  }
}

async function resetAll() {
  await fetch('/api/reset', {method:'POST'});
  allMetrics = [];
  buildGrid(numBots);
  connectSSE();
}

async function sendMsg() {
  const input = document.getElementById('userInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  const target = document.getElementById('targetSelect').value;
  const bot_ids = target === 'all' ? ['all'] : [target];
  const stagger = document.getElementById('cfgStagger').checked;
  const temporal = document.getElementById('cfgTemporal').checked;
  const spread = parseFloat(document.getElementById('cfgSpread').value) || 2.0;
  const temporalMin = parseFloat(document.getElementById('cfgTemporalMin').value) || 3.0;
  const temporalMax = parseFloat(document.getElementById('cfgTemporalMax').value) || 7.0;

  if (temporal && target === 'all') {
    await fetch('/api/send_temporal', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, bot_ids, interval_min: temporalMin, interval_max: temporalMax}),
    });
  } else if (stagger && target === 'all') {
    await fetch('/api/send_staggered', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, bot_ids, spread_s: spread}),
    });
  } else {
    await fetch('/api/send', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, bot_ids}),
    });
  }
}

// ── Auto-Run ──
async function startAutorun() {
  const duration = parseInt(document.getElementById('cfgAutorunDur').value) || 60;
  const stagger = document.getElementById('cfgStagger').checked;
  const temporal = document.getElementById('cfgTemporal').checked;
  const spread = parseFloat(document.getElementById('cfgSpread').value) || 2.0;
  const temporalMin = parseFloat(document.getElementById('cfgTemporalMin').value) || 3.0;
  const temporalMax = parseFloat(document.getElementById('cfgTemporalMax').value) || 7.0;
  await fetch('/api/autorun/start', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({duration_s: duration, spread_s: spread, stagger, temporal, interval_min: temporalMin, interval_max: temporalMax}),
  });
}

async function stopAutorun() {
  await fetch('/api/autorun/stop', {method: 'POST'});
}

// ── Live Refresh (debounced) ──
let _liveRefreshTimer = null;
function scheduleLiveRefresh() {
  if (_liveRefreshTimer) return;
  _liveRefreshTimer = setTimeout(() => {
    _liveRefreshTimer = null;
    if (document.getElementById('stats-tab').classList.contains('active')) refreshStats();
    if (document.getElementById('chart-tab').classList.contains('active')) drawFullChart();
  }, 500);
}

// ── Stats Tab ──
function refreshStats() {
  // Summary cards
  const summary = document.getElementById('stats-summary');
  const ttfts = allMetrics.filter(m=>m.ttft_s!==null).map(m=>m.ttft_s);
  const ttfps = allMetrics.filter(m=>m.ttfp_s!==null).map(m=>m.ttfp_s);
  const tpss = allMetrics.filter(m=>m.tokens_per_second>0).map(m=>m.tokens_per_second);
  const asrs = allMetrics.filter(m=>m.asr_latency_s!==null&&m.asr_latency_s!==undefined).map(m=>m.asr_latency_s);
  const ttss = allMetrics.filter(m=>m.tts_latency_s!==null&&m.tts_latency_s!==undefined).map(m=>m.tts_latency_s);
  const stacks = allMetrics.filter(m=>m.total_stack_s!==null&&m.total_stack_s!==undefined).map(m=>m.total_stack_s);

  const avg = a => a.length ? (a.reduce((s,v)=>s+v,0)/a.length) : 0;
  const p50 = a => { if(!a.length)return 0; const s=[...a].sort((x,y)=>x-y); return s[Math.floor(s.length/2)]; };
  const mn = a => a.length ? Math.min(...a) : 0;
  const mx = a => a.length ? Math.max(...a) : 0;

  const avgTTFTColor = TTFT_COLOR_MAP[ttftColorClass(avg(ttfts))] || '#fff';
  const p50TTFTColor = TTFT_COLOR_MAP[ttftColorClass(p50(ttfts))] || '#fff';
  const minTTFTColor = TTFT_COLOR_MAP[ttftColorClass(mn(ttfts))] || '#fff';
  const maxTTFTColor = TTFT_COLOR_MAP[ttftColorClass(mx(ttfts))] || '#fff';

  summary.innerHTML = `
    <div class="stat-card"><div class="label">Messages</div><div class="value">${allMetrics.length}</div></div>
    <div class="stat-card" style="border-color:#06b6d4"><div class="label" style="color:#06b6d4">Avg ASR</div><div class="value" style="color:#06b6d4">${asrs.length ? (avg(asrs)*1000).toFixed(0)+'ms' : '—'}</div><div class="sub">min: ${asrs.length ? (mn(asrs)*1000).toFixed(0)+'ms' : '—'} | max: ${asrs.length ? (mx(asrs)*1000).toFixed(0)+'ms' : '—'}</div></div>
    <div class="stat-card"><div class="label">Avg TTFT</div><div class="value" style="color:${avgTTFTColor}">${avg(ttfts).toFixed(3)}s</div><div class="sub">p50: <span style="color:${p50TTFTColor}">${p50(ttfts).toFixed(3)}s</span> | min: <span style="color:${minTTFTColor}">${mn(ttfts).toFixed(3)}s</span> | max: <span style="color:${maxTTFTColor}">${mx(ttfts).toFixed(3)}s</span></div></div>
    <div class="stat-card"><div class="label">Avg TTFP</div><div class="value">${avg(ttfps).toFixed(3)}s</div><div class="sub">p50: ${p50(ttfps).toFixed(3)}s</div></div>
    <div class="stat-card"><div class="label">Avg Tok/s</div><div class="value">${avg(tpss).toFixed(1)}</div><div class="sub">min: ${mn(tpss).toFixed(1)} | max: ${mx(tpss).toFixed(1)}</div></div>
    <div class="stat-card" style="border-color:#a855f7"><div class="label" style="color:#a855f7">Avg TTS</div><div class="value" style="color:#a855f7">${ttss.length ? (avg(ttss)*1000).toFixed(0)+'ms' : '—'}</div><div class="sub">min: ${ttss.length ? (mn(ttss)*1000).toFixed(0)+'ms' : '—'} | max: ${ttss.length ? (mx(ttss)*1000).toFixed(0)+'ms' : '—'}</div></div>
    <div class="stat-card" style="border-color:#f59e0b"><div class="label" style="color:#f59e0b">Avg Stack</div><div class="value" style="color:#f59e0b">${stacks.length ? avg(stacks).toFixed(2)+'s' : '—'}</div><div class="sub">min: ${stacks.length ? mn(stacks).toFixed(2)+'s' : '—'} | max: ${stacks.length ? mx(stacks).toFixed(2)+'s' : '—'}</div></div>
    <div class="stat-card"><div class="label">Max Conv Size</div><div class="value">${allMetrics.length ? Math.max(...allMetrics.map(m=>m.conv_size_tokens)).toLocaleString() : '0'}</div></div>
    <div class="stat-card"><div class="label">Total Compl. Tok</div><div class="value">${allMetrics.reduce((s,m)=>s+m.completion_tokens,0).toLocaleString()}</div></div>
  `;

  // Table
  const tbody = document.getElementById('stats-tbody');
  tbody.innerHTML = '';
  const sorted = [...allMetrics].sort((a,b) => a.timestamp.localeCompare(b.timestamp));
  for (const m of sorted) {
    const color = botState[m.bot_id]?.color || '#888';
    const ttftCls = ttftColorClass(m.ttft_s);
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><span class="dot" style="background:${color}"></span>${m.bot_id}</td>
      <td>${m.message_seq}</td>
      <td style="color:#06b6d4">${m.asr_latency_s != null ? (m.asr_latency_s*1000).toFixed(0)+'ms' : '—'}</td>
      <td class="${ttftCls}">${m.ttft_s !== null ? m.ttft_s.toFixed(3)+'s' : '—'}</td>
      <td class="${ttftCls}">${m.ttfp_s !== null ? m.ttfp_s.toFixed(3)+'s' : '—'}</td>
      <td>${m.tokens_per_second > 0 ? m.tokens_per_second.toFixed(1) : '—'}</td>
      <td style="color:#a855f7">${m.tts_latency_s != null ? (m.tts_latency_s*1000).toFixed(0)+'ms' : '—'}</td>
      <td style="color:#f59e0b">${m.total_stack_s != null ? m.total_stack_s.toFixed(2)+'s' : '—'}</td>
      <td>${m.conv_size_tokens}</td>
      <td>${m.completion_tokens}</td>
      <td>${m.total_duration_s.toFixed(2)}s</td>
      <td>${m.timestamp.slice(11,19)}</td>`;
    tbody.appendChild(tr);
  }

  // Timeline chart
  drawTimeline(sorted);
}

function drawTimeline(data) {
  drawTimelineChart('asr-timeline-canvas', 'ASR', '#06b6d4', data, 'asr_latency_s');
  drawTimelineChart('llm-timeline-canvas', 'LLM (TTFT)', '#3b82f6', data, 'ttft_s');
  drawTimelineChart('tts-timeline-canvas', 'TTS', '#a855f7', data, 'tts_latency_s');
}

function drawTimelineChart(canvasId, title, titleColor, data, metricKey) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width * 2;
  canvas.height = rect.height * 2;
  const ctx = canvas.getContext('2d');
  ctx.scale(2, 2);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  // Big title
  ctx.fillStyle = titleColor;
  ctx.font = 'bold 16px sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(title, 12, 20);

  const filtered = data.filter(d => d[metricKey] !== null && d[metricKey] !== undefined);
  if (filtered.length < 2) {
    ctx.fillStyle = '#333';
    ctx.font = '12px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Need 2+ data points', W/2, H/2);
    return;
  }

  const maxVal_ms = Math.min(1500, Math.max(...filtered.map(d => d[metricKey] * 1000)) * 1.15);
  const pad = {t:30, r:20, b:24, l:58};
  const cw = W - pad.l - pad.r;
  const ch = H - pad.t - pad.b;

  const t0 = new Date(filtered[0].timestamp).getTime();
  const tMax = new Date(filtered[filtered.length - 1].timestamp).getTime();
  const totalMinutes = (tMax - t0) / 60000;

  // Axes
  ctx.strokeStyle = '#222';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ch);
  ctx.lineTo(pad.l + cw, pad.t + ch);
  ctx.stroke();

  // Y labels
  ctx.fillStyle = '#999';
  ctx.font = 'bold 10px sans-serif';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = (maxVal_ms * i / 4);
    const y = pad.t + ch - (ch * i / 4);
    ctx.fillText(Math.round(v) + ' ms', pad.l - 6, y + 4);
    if (i > 0) {
      ctx.strokeStyle = '#1e1e1e';
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + cw, y);
      ctx.stroke();
    }
  }

  // X labels
  ctx.fillStyle = '#999';
  ctx.font = '9px sans-serif';
  ctx.textAlign = 'center';
  const xTickCount = Math.min(6, filtered.length);
  for (let i = 0; i <= xTickCount; i++) {
    const frac = i / xTickCount;
    const x = pad.l + frac * cw;
    const mins = totalMinutes * frac;
    ctx.fillText(mins.toFixed(1) + 'm', x, H - 4);
  }

  // Threshold lines (for LLM/TTFT)
  if (metricKey === 'ttft_s') {
    const th = getTTFTThresholds();
    for (const tl of [{ms: th.green, color: '#22c55e'}, {ms: th.yellow, color: '#eab308'}, {ms: th.orange, color: '#f97316'}]) {
      if (tl.ms <= maxVal_ms) {
        const y = pad.t + ch - (tl.ms / maxVal_ms) * ch;
        ctx.strokeStyle = tl.color;
        ctx.globalAlpha = 0.25;
        ctx.setLineDash([4,4]);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + cw, y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
      }
    }
  }

  // Group by bot
  const byBot = {};
  for (const d of filtered) {
    if (!byBot[d.bot_id]) byBot[d.bot_id] = [];
    byBot[d.bot_id].push(d);
  }

  // Draw per-bot lines + dots
  for (const [bid, pts] of Object.entries(byBot)) {
    const color = botState[bid]?.color || '#888';
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.globalAlpha = 0.85;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    const mapped = pts.map(p => {
      const elapsed = tMax > t0 ? (new Date(p.timestamp).getTime() - t0) / (tMax - t0) : 0.5;
      return {
        x: pad.l + elapsed * cw,
        y: pad.t + ch - (p[metricKey] * 1000 / maxVal_ms) * ch,
        val: p[metricKey],
      };
    });

    ctx.beginPath();
    mapped.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
    ctx.stroke();

    for (const p of mapped) {
      const dc = metricKey === 'ttft_s' ? ttftDotColor(p.val) : color;
      ctx.fillStyle = dc;
      ctx.globalAlpha = 0.2;
      ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = dc;
      ctx.beginPath(); ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  // Legend
  ctx.font = '9px sans-serif';
  let lx = pad.l + 70;
  for (const bid of Object.keys(byBot)) {
    const color = botState[bid]?.color || '#888';
    ctx.fillStyle = color;
    ctx.fillRect(lx, 12, 8, 8);
    ctx.fillStyle = '#666';
    ctx.textAlign = 'left';
    ctx.fillText(bid, lx + 11, 20);
    lx += ctx.measureText(bid).width + 24;
  }
}

// ── Full Charts (3 panels: ASR, LLM, TTS) ──
let chartZoom = {xMin: 0, xMax: 1};  // shared X zoom across all 3 charts
let chartYZooms = {asr: {yMin:0,yMax:1}, llm: {yMin:0,yMax:1}, tts: {yMin:0,yMax:1}};
let chartDragging = false;
let chartDragStart = {x:0, y:0};
let chartDragZoomStart = null;
let chartDragYZoomStart = null;
let chartDragKey = null;

function chartResetZoom() {
  chartZoom = {xMin: 0, xMax: 1};
  chartYZooms = {asr: {yMin:0,yMax:1}, llm: {yMin:0,yMax:1}, tts: {yMin:0,yMax:1}};
  drawFullChart();
}

const FULL_CHART_CONFIGS = [
  {canvasId: 'full-chart-asr', key: 'asr', title: 'ASR', titleColor: '#06b6d4', getMetric: () => 'asr_latency_s'},
  {canvasId: 'full-chart-llm', key: 'llm', title: 'LLM', titleColor: '#3b82f6', getMetric: () => document.getElementById('llmMetricSelect')?.value || 'ttft_s'},
  {canvasId: 'full-chart-tts', key: 'tts', title: 'TTS', titleColor: '#a855f7', getMetric: () => 'tts_latency_s'},
];

function drawFullChart() {
  for (const cfg of FULL_CHART_CONFIGS) drawOneFullChart(cfg);
}

function drawOneFullChart(cfg) {
  const canvas = document.getElementById(cfg.canvasId);
  if (!canvas) return;
  const panel = canvas.parentElement;
  const rect = panel.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const metric = cfg.getMetric();
  const metricLabels = {ttft_s:'TTFT',ttfp_s:'TTFP',asr_latency_s:'ASR Latency',tts_latency_s:'TTS 1st Sentence'};
  const subtitle = metricLabels[metric] || metric;
  const sorted = [...allMetrics].sort((a,b) => a.timestamp.localeCompare(b.timestamp));
  const validData = sorted.filter(d => d[metric] !== null && d[metric] !== undefined);

  // Big title
  ctx.fillStyle = cfg.titleColor;
  ctx.font = 'bold 20px sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(cfg.title, 14, 26);
  if (cfg.key === 'llm') {
    ctx.fillStyle = '#666';
    ctx.font = '13px sans-serif';
    ctx.fillText('(' + subtitle + ')', 14 + ctx.measureText(cfg.title).width + 8, 26);
  }

  if (validData.length < 1) {
    ctx.fillStyle = '#333';
    ctx.font = '14px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('No data yet', W/2, H/2);
    return;
  }

  const isTimingMetric = true; // all 3 are timing metrics
  const allVals = validData.map(d => d[metric] * 1000);
  const chartT0 = new Date(validData[0].timestamp).getTime();
  const elapsedMins = validData.map(d => (new Date(d.timestamp).getTime() - chartT0) / 60000);
  const dataXMin = 0;
  const dataXMax = elapsedMins[elapsedMins.length - 1] || 1;
  const dataYMin = 0;
  let dataYMax = Math.min(1500, Math.max(...allVals) * 1.15 || 1);

  const yz = chartYZooms[cfg.key];
  const viewXMin = dataXMin + chartZoom.xMin * (dataXMax - dataXMin);
  const viewXMax = dataXMin + chartZoom.xMax * (dataXMax - dataXMin);
  const viewYMin = dataYMin + yz.yMin * (dataYMax - dataYMin);
  const viewYMax = dataYMin + yz.yMax * (dataYMax - dataYMin);

  const pad = {t:36, r:30, b:30, l:68};
  const cw = W - pad.l - pad.r;
  const ch = H - pad.t - pad.b;

  function toX(i) { return pad.l + ((i - viewXMin) / (viewXMax - viewXMin)) * cw; }
  function toY(v) { return pad.t + ch - ((v - viewYMin) / (viewYMax - viewYMin)) * ch; }

  ctx.fillStyle = '#0a0a0a';
  ctx.fillRect(pad.l, pad.t, cw, ch);

  // Grid
  ctx.strokeStyle = '#1e1e1e'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = viewYMin + (viewYMax - viewYMin) * i / 4;
    const y = toY(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + cw, y); ctx.stroke();
    ctx.fillStyle = '#999'; ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText(Math.round(v) + ' ms', pad.l - 8, y + 4);
  }
  const xTicks = Math.min(10, validData.length);
  for (let i = 1; i < xTicks; i++) {
    const xi = viewXMin + (viewXMax - viewXMin) * i / xTicks;
    const x = toX(xi);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ch); ctx.stroke();
    ctx.fillStyle = '#999'; ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(xi.toFixed(1) + 'm', x, pad.t + ch + 14);
  }

  // Threshold lines for LLM
  if (cfg.key === 'llm') {
    const th = getTTFTThresholds();
    for (const tl of [{ms:th.green,color:'#22c55e'},{ms:th.yellow,color:'#eab308'},{ms:th.orange,color:'#f97316'}]) {
      if (tl.ms >= viewYMin && tl.ms <= viewYMax) {
        const y = toY(tl.ms);
        ctx.strokeStyle = tl.color; ctx.globalAlpha = 0.3; ctx.setLineDash([6,4]);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + cw, y); ctx.stroke();
        ctx.setLineDash([]); ctx.globalAlpha = 1;
        ctx.fillStyle = tl.color; ctx.font = '9px sans-serif'; ctx.textAlign = 'left';
        ctx.fillText(tl.ms + 'ms', pad.l + cw + 4, y + 3);
      }
    }
  }

  // Axes
  ctx.strokeStyle = '#333'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ch); ctx.lineTo(pad.l + cw, pad.t + ch); ctx.stroke();

  // Group by bot
  const byBot = {};
  for (let i = 0; i < validData.length; i++) {
    const d = validData[i];
    if (!byBot[d.bot_id]) byBot[d.bot_id] = [];
    byBot[d.bot_id].push({idx: elapsedMins[i], val: d[metric] * 1000, data: d});
  }

  const chartDotsForTooltip = [];

  for (const [bid, pts] of Object.entries(byBot)) {
    const color = botState[bid]?.color || '#888';
    ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.globalAlpha = 0.85;
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    ctx.beginPath();
    pts.forEach((p, i) => { const x = toX(p.idx), y = toY(p.val); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); });
    ctx.stroke(); ctx.globalAlpha = 1;

    for (const p of pts) {
      const x = toX(p.idx), y = toY(p.val);
      if (x < pad.l - 8 || x > pad.l + cw + 8 || y < pad.t - 8 || y > pad.t + ch + 8) continue;
      const dotColor = cfg.key === 'llm' ? ttftDotColor(p.val / 1000) : color;
      ctx.fillStyle = dotColor; ctx.globalAlpha = 0.25;
      ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = 1; ctx.fillStyle = dotColor;
      ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#000';
      ctx.beginPath(); ctx.arc(x, y, 1.5, 0, Math.PI * 2); ctx.fill();
      chartDotsForTooltip.push({x, y, bid, val: p.val, data: p.data, color});
    }
  }

  // Legend
  ctx.font = '11px sans-serif';
  let lx = pad.l + 10; const ly = pad.t + 6;
  const totalLegendW = Object.keys(byBot).reduce((s, bid) => s + ctx.measureText(bid).width + 36, 0);
  ctx.fillStyle = 'rgba(0,0,0,0.6)';
  ctx.beginPath(); ctx.roundRect(lx - 6, ly - 2, totalLegendW + 8, 18, 4); ctx.fill();
  for (const bid of Object.keys(byBot)) {
    const color = botState[bid]?.color || '#888';
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(lx + 4, ly + 7, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#bbb'; ctx.textAlign = 'left'; ctx.fillText(bid, lx + 12, ly + 11);
    lx += ctx.measureText(bid).width + 36;
  }

  canvas._chartDots = chartDotsForTooltip;
  canvas._chartKey = cfg.key;
  canvas._chartMetric = metric;
}

// Chart mouse interactions for all 3 panels
(function() {
  const panels = FULL_CHART_CONFIGS.map(cfg => ({
    canvas: document.getElementById(cfg.canvasId),
    tooltip: document.getElementById(cfg.canvasId)?.parentElement?.querySelector('.chart-tooltip-el'),
    key: cfg.key,
  })).filter(p => p.canvas);

  for (const p of panels) {
    p.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const zoomFactor = e.deltaY > 0 ? 1.15 : 0.87;
      const rect = p.canvas.getBoundingClientRect();
      const mx = (e.clientX - rect.left) / rect.width;
      const my = (e.clientY - rect.top) / rect.height;

      // Shared X zoom
      const xRange = chartZoom.xMax - chartZoom.xMin;
      const newXRange = Math.min(1, xRange * zoomFactor);
      chartZoom.xMin = Math.max(0, chartZoom.xMin + (xRange - newXRange) * mx);
      chartZoom.xMax = Math.min(1, chartZoom.xMin + newXRange);
      chartZoom.xMin = chartZoom.xMax - newXRange;
      if (chartZoom.xMin < 0) { chartZoom.xMin = 0; chartZoom.xMax = newXRange; }

      // Per-chart Y zoom
      const yz = chartYZooms[p.key];
      const yRange = yz.yMax - yz.yMin;
      const newYRange = Math.min(1, yRange * zoomFactor);
      yz.yMin = Math.max(0, yz.yMin + (yRange - newYRange) * (1 - my));
      yz.yMax = Math.min(1, yz.yMin + newYRange);
      yz.yMin = yz.yMax - newYRange;
      if (yz.yMin < 0) { yz.yMin = 0; yz.yMax = newYRange; }

      drawFullChart();
    }, {passive: false});

    p.canvas.addEventListener('mousedown', (e) => {
      chartDragging = true;
      chartDragKey = p.key;
      chartDragStart = {x: e.clientX, y: e.clientY};
      chartDragZoomStart = {...chartZoom};
      chartDragYZoomStart = {...chartYZooms[p.key]};
      p.canvas.style.cursor = 'grabbing';
    });

    p.canvas.addEventListener('mouseleave', () => {
      if (p.tooltip) p.tooltip.style.display = 'none';
    });

    p.canvas.style.cursor = 'grab';
  }

  window.addEventListener('mousemove', (e) => {
    if (chartDragging && chartDragKey) {
      const panel = panels.find(pp => pp.key === chartDragKey);
      if (!panel) return;
      const rect = panel.canvas.getBoundingClientRect();
      const dx = (e.clientX - chartDragStart.x) / rect.width;
      const dy = (e.clientY - chartDragStart.y) / rect.height;
      const xRange = chartDragZoomStart.xMax - chartDragZoomStart.xMin;
      let newXMin = chartDragZoomStart.xMin - dx * xRange;
      newXMin = Math.max(0, Math.min(1 - xRange, newXMin));
      chartZoom.xMin = newXMin;
      chartZoom.xMax = newXMin + xRange;

      const yz = chartYZooms[chartDragKey];
      const yRange = chartDragYZoomStart.yMax - chartDragYZoomStart.yMin;
      let newYMin = chartDragYZoomStart.yMin + dy * yRange;
      newYMin = Math.max(0, Math.min(1 - yRange, newYMin));
      yz.yMin = newYMin;
      yz.yMax = newYMin + yRange;

      drawFullChart();
      return;
    }

    // Tooltip on hover
    for (const p of panels) {
      const rect = p.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (mx < 0 || mx > rect.width || my < 0 || my > rect.height) {
        if (p.tooltip) p.tooltip.style.display = 'none';
        continue;
      }
      if (!p.canvas._chartDots || !p.tooltip) continue;
      let closest = null, closestDist = Infinity;
      for (const dot of p.canvas._chartDots) {
        const dist = Math.sqrt((mx - dot.x)**2 + (my - dot.y)**2);
        if (dist < closestDist) { closestDist = dist; closest = dot; }
      }
      if (closest && closestDist < 20) {
        const d = closest.data;
        const metric = p.canvas._chartMetric;
        const metricLabels = {ttft_s:'TTFT',ttfp_s:'TTFP',asr_latency_s:'ASR',tts_latency_s:'TTS'};
        const valFmt = Math.round(closest.val) + ' ms';
        p.tooltip.innerHTML = `<span style="color:${closest.color};font-weight:700">${closest.bid}</span> &middot; Seq ${d.message_seq}<br>`
          + `<span style="color:#fff">${metricLabels[metric]||metric}: ${valFmt}</span><br>`
          + `TTFT: ${d.ttft_s !== null ? Math.round(d.ttft_s*1000)+' ms' : '—'} &middot; ${d.tokens_per_second > 0 ? d.tokens_per_second.toFixed(1)+' tok/s' : ''}<br>`
          + `Conv: ${d.conv_size_tokens} &middot; Compl: ${d.completion_tokens}`;
        p.tooltip.style.display = 'block';
        let tx = closest.x + 14, ty = closest.y - 10;
        if (tx + 200 > rect.width) tx = closest.x - 210;
        if (ty < 0) ty = 10;
        p.tooltip.style.left = tx + 'px';
        p.tooltip.style.top = ty + 'px';
        p.canvas.style.cursor = 'crosshair';
      } else {
        p.tooltip.style.display = 'none';
        if (!chartDragging) p.canvas.style.cursor = 'grab';
      }
    }
  });

  window.addEventListener('mouseup', () => {
    if (chartDragging) {
      chartDragging = false;
      chartDragKey = null;
      for (const p of panels) p.canvas.style.cursor = 'grab';
    }
  });
})();

async function exportJSON() {
  const r = await fetch('/api/export');
  const data = await r.json();
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `vlm_bench_${new Date().toISOString().slice(0,19).replace(/:/g,'-')}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

// ── Init ──
buildGrid(numBots);
connectSSE();
</script>

</body>
</html>"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8501, debug=False, threaded=True)
