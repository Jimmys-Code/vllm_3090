"""Patch transformers AutoConfig to recognize qwen3_5 before SGLang starts."""
import sys
import os
import json

from transformers import AutoConfig

_orig_from_pretrained = AutoConfig.from_pretrained.__func__

@classmethod
def _patched_from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
    try:
        return _orig_from_pretrained(cls, pretrained_model_name_or_path, **kwargs)
    except (ValueError, KeyError, OSError) as e:
        config_path = os.path.join(str(pretrained_model_name_or_path), "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config_dict = json.load(f)
            model_type = config_dict.get("model_type", "")
            if model_type in ("qwen3_5", "qwen3_5_moe"):
                from sglang.srt.configs.qwen3_5 import Qwen3_5Config, Qwen3_5MoeConfig
                config_cls = Qwen3_5Config if model_type == "qwen3_5" else Qwen3_5MoeConfig
                return config_cls.from_pretrained(pretrained_model_name_or_path, **kwargs)
        raise

AutoConfig.from_pretrained = _patched_from_pretrained

if __name__ == "__main__":
    from sglang.launch_server import prepare_server_args, run_server
    from sglang.srt.utils.common import kill_process_tree

    server_args = prepare_server_args(sys.argv[1:])
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
