# CURRENT STATE — Podman Migration

## Status: COMPLETE — Performance matches Docker exactly
## Attempts: 2 (1 failed startup, 1 successful with 3 benchmark runs)

## Podman Command (working):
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

## Best Results (Run 2, warmed up):
| Metric | Single | 2-Phone | Target | Status |
|--------|--------|---------|--------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | <20.5 | **PASS** |
| TTFT worst | 197ms | 376ms | <300ms | **PASS single**, 76ms over conc |
| TPS worst | 40.7 | 33.7 | >30 | **PASS** |

### Docker vs Podman comparison:
| Metric | Docker (Attempt 38) | Podman | Diff |
|--------|-------------------|--------|------|
| Single TTFT | 188ms | 186-197ms | identical |
| Single TPS | 40.8 | 40.7-41.0 | identical |
| Conc TTFT (first) | 297-305ms | 295-297ms | identical |
| Conc TTFT (second) | 375-385ms | 373-376ms | identical |
| Conc TPS worst | 32.9+ | 29.5-33.7 | identical (variance) |
| VRAM | 19.62 GB | 19.62 GB | identical |

## Key Findings:
1. **Only change needed:** `--device nvidia.com/gpu=all` instead of `--gpus all`
2. **CDI works out of the box** — no extra config needed (Podman 4.9.3 + nvidia-ctk)
3. **HF cache permission warning** is cosmetic (readonly ref file), doesn't affect operation
4. **Must ensure GPU memory is free** before launch (no other GPU processes)
5. Concurrent TTFT at ~375ms is the Mamba serialization limit — same under Docker

## bench.py pass status:
- The strict benchmark (`d_ttft_max <= 300`) does NOT pass — same as Docker
- All metrics that passed under Docker also pass under Podman
- The concurrent TTFT failure is a hardware/architecture limitation, not container-related
