# try_these.txt Results

## Config 1: gpu-mem=0.95, max-model-len=16096, max-num-seqs=1
**CRASHED** — Not enough free VRAM. Needs 22.35 GiB, only 22.32 GiB free on startup.

## Config 2 (modified): gpu-mem=0.91, max-model-len=14000, max-num-seqs=1
(Original was gpu-mem=0.87 which only gets 1 KV block. Tested at 0.91 per user request.)

KV cache: 10,976 tokens / 1.37 GiB. Max concurrency 2.33x. No prefix caching.

| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.45 GB | 21.45 GB | <20.5 GB | FAIL |
| TTFT | 6844-6913ms | 6914-16606ms | <300ms | FAIL |
| TPS | 39.4 | 39.0 | >30 | PASS |

**Notes:**
- No prefix caching = full recomputation every request = 6.9s TTFT
- max-num-seqs=1 serializes requests, so concurrent TPS is fine (39.0) but TTFT stacks (16.6s for queued request)
- TPS is consistent because there's no contention — requests just wait in queue
- This config is only viable if TTFT doesn't matter
