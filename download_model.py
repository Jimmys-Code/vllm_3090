#!/usr/bin/env python3
"""Download models from Hugging Face."""

import sys
import os
from huggingface_hub import snapshot_download

MODELS = {
    "gptq": "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
    "awq": "cyankiwi/Qwen3.5-35B-A3B-AWQ-4bit",
}

if len(sys.argv) > 1 and sys.argv[1] in MODELS:
    repo_id = MODELS[sys.argv[1]]
else:
    repo_id = sys.argv[1] if len(sys.argv) > 1 else MODELS["awq"]

dir_name = repo_id.split("/")[-1]
local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), dir_name)

print(f"Downloading {repo_id} to {local_dir}...")
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
)
print(f"Done! Model saved to {local_dir}")
