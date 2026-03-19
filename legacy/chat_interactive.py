#!/usr/bin/env python3
"""Interactive chat with real-time metrics display."""

import json
import time
import sys
import httpx
from pathlib import Path
from rich.console import Console
from rich.prompt import Prompt

console = Console()

# Load system prompt
SYSTEM_PROMPT_FILE = Path(__file__).parent / "system_prompt.txt"
SYSTEM_PROMPT = SYSTEM_PROMPT_FILE.read_text() if SYSTEM_PROMPT_FILE.exists() else ""

API_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "cyankiwi/Qwen3.5-27B-AWQ-4bit"

conversation_history = []


def stream_response(user_message: str):
    """Stream a response and measure metrics."""
    conversation_history.append({"role": "user", "content": user_message})

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.7,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    start_time = time.perf_counter()
    first_token_time = None
    first_sentence_time = None
    token_count = 0
    full_response = ""
    sentence_enders = {'.', '!', '?', ',', ';', ':'}

    try:
        with httpx.Client(timeout=120.0) as client:
            with client.stream("POST", API_URL, json=payload) as response:
                response.raise_for_status()

                console.print("[bold blue]Assistant:[/] ", end="")

                for line in response.iter_lines():
                    if not line or line == "data: [DONE]":
                        continue

                    if line.startswith("data: "):
                        line = line[6:]

                    try:
                        data = json.loads(line)
                        delta = data.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")

                        if content:
                            now = time.perf_counter()

                            if first_token_time is None:
                                first_token_time = now

                            if first_sentence_time is None:
                                for char in content:
                                    if char in sentence_enders:
                                        first_sentence_time = now
                                        break

                            token_count += 1
                            full_response += content
                            print(content, end="", flush=True)

                    except json.JSONDecodeError:
                        continue

        print()  # newline after response

        # Calculate final metrics
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        ttft_ms = (first_token_time - start_time) * 1000 if first_token_time else 0
        ttfs_ms = (first_sentence_time - start_time) * 1000 if first_sentence_time else 0

        if first_token_time and token_count > 1:
            generation_time = end_time - first_token_time
            tps = (token_count - 1) / generation_time if generation_time > 0 else 0
        else:
            tps = 0

        # Color-coded metrics
        ttft_color = "green" if ttft_ms < 300 else "yellow" if ttft_ms < 500 else "red"
        tps_color = "green" if tps > 30 else "yellow" if tps > 20 else "red"

        console.print(
            f"[dim]TTFT:[/] [{ttft_color}]{ttft_ms:.0f}ms[/]  "
            f"[dim]TT-Punct:[/] [cyan]{ttfs_ms:.0f}ms[/]  "
            f"[dim]TPS:[/] [{tps_color}]{tps:.1f}[/]  "
            f"[dim]Tokens:[/] {token_count}  "
            f"[dim]Total:[/] {elapsed:.2f}s"
        )

        conversation_history.append({"role": "assistant", "content": full_response})
        return full_response

    except httpx.ConnectError:
        console.print("[red]Error: Cannot connect to server at localhost:8000[/]")
        return None
    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        return None


def main():
    console.print("[bold green]vLLM Chat[/] [dim](TTFT/TPS/TT-Punct metrics)[/]")
    console.print("[dim]/clear = reset, /quit = exit[/]\n")

    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/]")

            if not user_input.strip():
                continue

            if user_input.strip().lower() == "/quit":
                break

            if user_input.strip().lower() == "/clear":
                conversation_history.clear()
                console.print("[dim]Cleared.[/]")
                continue

            stream_response(user_input)
            print()

        except KeyboardInterrupt:
            print()
            continue
        except EOFError:
            break


if __name__ == "__main__":
    main()
