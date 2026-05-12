#!/usr/bin/env python3
"""Download Qwen3.5-35B-A3B-GPTQ-Int4 from Hugging Face."""

from huggingface_hub import snapshot_download

REPO_ID = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
LOCAL_DIR = "/home/s6000/jimmys_projects/vllm_3090/Qwen3.5-35B-A3B-GPTQ-Int4"

print(f"Downloading {REPO_ID} → {LOCAL_DIR}")
snapshot_download(
    repo_id=REPO_ID,
    local_dir=LOCAL_DIR,
    resume_download=True,
)
print("Done!")
