from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3.5-27B-GPTQ-Int4",
    local_dir="Qwen3.5-27B-GPTQ-Int4",
)
