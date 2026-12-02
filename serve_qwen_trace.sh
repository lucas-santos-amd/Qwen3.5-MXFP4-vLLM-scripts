#!/bin/bash

MODEL_PATH="${1:-/data/models/Qwen3.5-397B-A17B-MXFP4}"
TRACE_DIR="${TRACE_DIR:-/triton_dev/hhome/traces_qwen3.5}"
export VLLM_ROCM_USE_AITER=1

EXPERT_PARALLEL="--enable-expert-parallel"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-ROCM_AITER_UNIFIED_ATTN}"
MOE_BACKEND="${MOE_BACKEND:-aiter_triton_mxfp4_mxfp4}"

rm -rf ~/.cache/vllm /tmp/torchinductor*
vllm serve $MODEL_PATH \
    --tensor-parallel-size=2 $EXPERT_PARALLEL \
    --gpu-memory-utilization=0.9 \
    --dtype=auto --kv-cache-dtype=fp8 \
    --attention-backend=$ATTENTION_BACKEND \
    --moe-backend=$MOE_BACKEND \
    --max-num-batched-tokens=32768 \
    --language-model-only \
    --reasoning-parser qwen3 \
    --no-enable-prefix-caching \
    --disable-uvicorn-access-log \
    --max-model-len 32768 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --port 8002 \
    --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$TRACE_DIR\", \"torch_profiler_with_stack\": false}"
