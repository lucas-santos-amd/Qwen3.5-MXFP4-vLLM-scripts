#!/bin/bash

MODEL_PATH="${1:-/data/models/Qwen3.5-397B-A17B-MXFP4}"
export VLLM_ROCM_USE_AITER=1

EXPERT_PARALLEL="--enable-expert-parallel"
# gfx1250: ROCM_AITER_FA's fp8 paths are gfx950-only; auto MoE selection never
# picks the Triton W4A4 kernel and falls back to emulation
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
    --port 8002
