GOAL
- VRAM: < 20.5 GB
  - TTFT: < 300ms                                                                  
  - Context size: 12k                                                              
  - System prompt: ~7-8k (your NQ Solar knowledge base)
  - speed: above 30 per second ideal above 40
  - Concurrency: working two agents with same prompt runing at the sam speed 

Anytime you get something that's close that meets the requirements or is extremely close to the requirements, save it as a save the command in success/

Here is the strategy. I want you to rotate between these phases


phase one 

start VLLM with these settings If you if you haven't tried these already.

# =============================================================================
# Qwen3.5-27B-AWQ-4bit — BEST CONFIG for RTX 3090
# =============================================================================
#
# RESULTS (post-warmup, thinking disabled):
#   Single:       TTFT=81ms   TPS=40.9

# To disable thinking per-request, add to API call:
#   "chat_template_kwargs": {"enable_thinking": false}
#
# =============================================================================

docker run --gpus all \
    -p 8000:8000 \
    --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:working \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 9000 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.91 \
    --kv-cache-dtype fp8 \
    --max-num-seqs 2 \
    --language-model-only \
    --enable-prefix-caching \
    --max-num-batched-tokens 1568
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'

phase 2 
Sleep run a sleep command for five minutes.

phase 3 Test that the server responds using

chat.sh

sleep for another 2mins It usually takes at least a minute for this first response to come.


phase 3
Run benchmark To see if the requirements are met 

phase 4 
If successful, save the res uh the results the command, the Docker run command into the success folder 

phase 5 
Create research subagents to uh search online and sort of figure out what other parameters we can try and what other tweaks can be made.
And then start again.

Keep going, do not stop until you find at least three successful configurations. Once you finish, go back to step one and never repeat commands keep a mark down file of your attempts With the results and the commands for each temp.