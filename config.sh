# Shared settings, sourced by every script. Each can be overridden from the
# environment for one run, e.g. PORT=8003 bash serve_qwen.sh

: "${MODEL_PATH:=/data/models/Qwen3.5-397B-A17B-MXFP4}"
: "${PORT:=8002}"
# Tensor-parallel size of the server and the divisor of the per-GPU throughput
: "${NUM_GPUS:=2}"
# 1: --enable-expert-parallel (EP = NUM_GPUS), 0: tensor-parallel MoE
: "${EXPERT_PARALLEL:=1}"

# gfx1250: ROCM_AITER_FA's fp8 paths are gfx950-only; auto MoE selection never
# picks the Triton W4A4 kernel and falls back to emulation
: "${ATTENTION_BACKEND:=ROCM_AITER_UNIFIED_ATTN}"
: "${MOE_BACKEND:=aiter_triton_mxfp4_mxfp4}"

: "${TRACE_DIR:=/triton_dev/hhome/traces_qwen3.5}"

: "${AGENTX_VENV:=$HOME/.venv-agentx}"
: "${AGENTX_VERSION:=1.0.14}"
# Qwen3.5's native context is 262144; InferenceX runs qwen3.5 on the 256k corpus
: "${AGENTX_DATASET:=semianalysis_cc_traces_weka_062126_256k}"

: "${BURSTGPT_CSV:=/triton_dev/kimi-k2.6/BurstGPT_without_fails_2.csv}"
