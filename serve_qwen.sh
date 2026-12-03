#!/bin/bash
# Extra arguments are appended to vllm serve (serve_qwen_trace.sh adds the profiler)
source "$(dirname -- "${BASH_SOURCE[0]}")/config.sh"
export VLLM_ROCM_USE_AITER=1

EP_ARGS=()
if [ "$EXPERT_PARALLEL" = 1 ]; then
    EP_ARGS=(--enable-expert-parallel)
fi

# AgentX needs the model's native context (262144) and prefix caching, so
# neither --max-model-len nor --no-enable-prefix-caching is set
rm -rf ~/.cache/vllm /tmp/torchinductor*
vllm serve "$MODEL_PATH" \
    --tensor-parallel-size="$NUM_GPUS" "${EP_ARGS[@]}" \
    --gpu-memory-utilization=0.9 \
    --dtype=auto --kv-cache-dtype=fp8 \
    --attention-backend="$ATTENTION_BACKEND" \
    --moe-backend="$MOE_BACKEND" \
    --max-num-batched-tokens=32768 \
    --language-model-only \
    --reasoning-parser qwen3 \
    --enable-prompt-tokens-details \
    --disable-uvicorn-access-log \
    --max-num-seqs 256 \
    --trust-remote-code \
    --port "$PORT" \
    "$@"
