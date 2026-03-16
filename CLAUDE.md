# MISSION: Get vLLM Running Under Podman

## READ THIS FIRST — EVERY TIME

You are an autonomous AI agent. Your mission is to get the proven vLLM configuration running under **Podman** (not Docker) and passing the benchmark. Keep trying until `bench.py` passes. If context fills up, re-read this file and `state_podman/progress.md` to resume.

**The vLLM config itself is already optimized.** Do NOT change model parameters, batch sizes, GPU memory utilization, etc. The only job is to make Podman run the same config that Docker runs successfully.

---

## THE CONFIG (do not change vLLM flags)

```bash
podman run -d --name vllm-bench --device nvidia.com/gpu=all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 12000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.90 --kv-cache-dtype auto \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

### Key Podman differences from Docker:
- `--device nvidia.com/gpu=all` instead of `--gpus all` (NVIDIA CDI, confirmed working)
- Everything else should be the same
- If CDI doesn't work, try `--hooks-dir=/usr/share/containers/oci/hooks.d/` or NVIDIA Container Toolkit hooks

---

## TARGETS (same as Docker results)

| Metric | Target | How to measure |
|--------|--------|----------------|
| VRAM | < 20.5 GB | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` |
| TTFT | < 300 ms | `bench.py` single user worst case |
| TPS | > 30 tok/s | `bench.py` concurrent worst case |
| Server starts | Yes | `/health` endpoint responds |

---

## THE LOOP

```
1. READ STATE
   - Read state_podman/progress.md
   - Read state_podman/attempts.md to avoid repeats

2. STOP ANY EXISTING CONTAINER
   - podman stop vllm-bench; podman rm vllm-bench
   - Also: docker stop vllm-bench; docker rm vllm-bench (in case Docker one is running)

3. PULL IMAGE (if needed)
   - podman pull vllm/vllm-openai:nightly

4. RUN THE CONFIG
   - Use podman command from state_podman/current_config.sh
   - Check logs: podman logs -f vllm-bench (watch for errors)
   - Wait for /health (poll every 5s, up to 5 min — model loading is slow)

5. IF IT STARTS:
   - Warmup: ./chat.sh && ./chat.sh
   - Benchmark: python3 bench.py
   - Record results + VRAM
   - Log to state_podman/attempts.md
   - If bench.py passes → DONE! Update progress.md as SUCCESS

6. IF IT FAILS:
   - Check podman logs vllm-bench for the error
   - Log the failure to state_podman/attempts.md
   - Research the error, adjust podman flags (NOT vLLM flags)
   - Update state_podman/current_config.sh with fix
   - GOTO 1
```

---

## TROUBLESHOOTING GUIDE

### Common Podman + GPU issues:
1. **"CDI device not found"** → Run: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`
2. **"OCI runtime error"** → Check nvidia-container-toolkit is installed, try `--security-opt=label=disable`
3. **Permission denied on volume** → Add `:Z` to volume mount: `-v ~/.cache/huggingface:/root/.cache/huggingface:Z`
4. **Rootless podman GPU issues** → May need `podman run` with sudo, or configure rootless NVIDIA access
5. **IPC issues** → `--ipc=host` should work, but try without if problems
6. **Image pull fails** → `podman pull docker.io/vllm/vllm-openai:nightly` (explicit registry)
7. **Container exits immediately** → Check `podman logs vllm-bench` for startup errors

### Debugging commands:
```bash
podman logs vllm-bench                    # Check startup logs
podman logs -f vllm-bench 2>&1 | head -50 # First 50 lines
podman inspect vllm-bench                 # Container config
nvidia-smi                                # GPU visible?
nvidia-ctk cdi list                       # CDI devices available?
curl http://localhost:8000/health          # Server up?
```

---

## STATE FILES

| File | Purpose |
|------|---------|
| `CLAUDE.md` | This file — the mission plan |
| `state_podman/progress.md` | Current state, what to try next |
| `state_podman/attempts.md` | Log of every attempt |
| `state_podman/current_config.sh` | Podman command being tested |
| `bench.py` | Benchmark script |
| `chat.sh` | Warmup/smoke test |
| `system_prompt.txt` | ~7-8k token system prompt |

---

## RULES

1. **Keep going until bench.py passes.** Don't stop on first failure.
2. **Do NOT change vLLM model flags.** Only change Podman container flags.
3. **Log every attempt** to `state_podman/attempts.md`.
4. **Update state files** before moving to next attempt.
5. **Container name:** always `vllm-bench`.
6. **Kill both docker AND podman** containers before starting (avoid port conflicts).
7. **If a config crashes**, log it, check logs, fix podman flags, try again.
8. **Research in parallel** — use Agent tool for background research while waiting.
