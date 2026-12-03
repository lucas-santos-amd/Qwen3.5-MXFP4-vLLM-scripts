#!/bin/bash
# Torch-profiles the server under one of two workloads.
# Needs the server started with serve_qwen_trace.sh (--profiler-config must be set
# on the SERVER; the client only triggers /start_profile and /stop_profile).
#   agentx: AgentX fast mode. Waits for its profiling phase so warmup and cache
#           priming are not traced, records PROFILE_SECONDS, then cancels the
#           client: the client run is only load, not a benchmark result.
#           Realistic batches (long cached-prefix prefills mixed with decode),
#           but they differ run to run since AgentX is closed loop.
#   random: vllm bench serve --profile over one wave of CONC fixed-length
#           requests (ISL / OSL), traced from start to end. Same shapes every run.
# Usage: bash profile_qwen.sh [agentx|random] [concurrency]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

WORKLOAD="${1:-agentx}"

# agentx
PROFILE_DELAY="${PROFILE_DELAY:-60}"
PROFILE_SECONDS="${PROFILE_SECONDS:-20}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-7200}"
# random
ISL="${ISL:-1024}"
OSL="${OSL:-1024}"
RANGE_RATIO="${RANGE_RATIO:-0}"

curl -sf "http://localhost:$PORT/health" > /dev/null || {
    echo "ERROR: Server not running on port $PORT"
    exit 1
}

profile_agentx() {
    local conc="$1"
    local out_dir="results_profile_agentx_c${conc}_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$out_dir"

    OUT_DIR="$out_dir" setsid bash "$SCRIPT_DIR/bench_qwen.sh" fast "$conc" > "$out_dir/bench.log" 2>&1 &
    BENCH_PID=$!
    trap 'kill -INT -- -"$BENCH_PID" 2> /dev/null || true' EXIT

    echo "Waiting for the AgentX profiling phase (warmup first)..."
    local start=$SECONDS
    until grep -rqiE "phase [^|]*profiling[^|]* started" "$out_dir" 2> /dev/null; do
        kill -0 "$BENCH_PID" 2> /dev/null || { echo "ERROR: AgentX exited, see $out_dir/bench.log"; exit 1; }
        (( SECONDS - start < WAIT_TIMEOUT )) || { echo "ERROR: no profiling phase after ${WAIT_TIMEOUT}s"; exit 1; }
        sleep 1
    done

    sleep "$PROFILE_DELAY"
    curl -sf -X POST "http://localhost:$PORT/start_profile"
    echo "Profiling for ${PROFILE_SECONDS}s..."
    sleep "$PROFILE_SECONDS"
    curl -sf -X POST "http://localhost:$PORT/stop_profile"
}

profile_random() {
    local conc="$1"
    local out_dir="results_profile_random_isl${ISL}_osl${OSL}_c${conc}_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$out_dir"

    vllm bench serve \
        --model="$MODEL_PATH" \
        --backend=vllm \
        --trust-remote-code \
        --base-url="http://localhost:$PORT" \
        --dataset-name=random \
        --random-input-len="$ISL" \
        --random-output-len="$OSL" \
        --random-range-ratio "$RANGE_RATIO" \
        --num-prompts="$conc" \
        --max-concurrency="$conc" \
        --request-rate=inf \
        --ignore-eos \
        --temperature=0 \
        --profile \
        --percentile-metrics="ttft,tpot,itl,e2el" 2>&1 | tee "$out_dir/result_profile.txt"
}

case "$WORKLOAD" in
    agentx) profile_agentx "${2:-16}" ;;
    random) profile_random "${2:-64}" ;;
    *) echo "ERROR: workload must be agentx or random, got '$WORKLOAD'"; exit 1 ;;
esac

ls -lh "$TRACE_DIR"
