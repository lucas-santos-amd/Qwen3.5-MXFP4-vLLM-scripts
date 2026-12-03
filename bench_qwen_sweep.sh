#!/bin/bash
# AgentX concurrency sweep. Starts a fresh server for every point, as InferenceX
# does, so no point inherits another one's prefix cache. Each point's table is
# printed as soon as it finishes; the combined table is printed at the end.
# Usage: bash bench_qwen_sweep.sh [fast|full]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

MODE="${1:-fast}"
CONC_LIST=(1 4 8 16 32 64)
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-3600}"

SWEEP_DIR="sweep_agentx_${MODE}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SWEEP_DIR"
RUN_DIRS=()

for CONC in "${CONC_LIST[@]}"; do
    RUN_DIR="$SWEEP_DIR/results_agentx_${MODE}_c${CONC}_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_DIR"
    echo "========================================="
    echo "AgentX $MODE, CONC=$CONC -> $RUN_DIR"
    echo "========================================="

    bash "$SCRIPT_DIR/kill_qwen.sh"
    bash "$SCRIPT_DIR/serve_qwen.sh" > "$RUN_DIR/server.log" 2>&1 &
    SERVER_PID=$!

    START=$SECONDS
    until curl -sf "http://localhost:$PORT/health" > /dev/null; do
        kill -0 "$SERVER_PID" 2> /dev/null || { echo "ERROR: server exited, see $RUN_DIR/server.log"; exit 1; }
        (( SECONDS - START < SERVER_START_TIMEOUT )) || { echo "ERROR: server not up after ${SERVER_START_TIMEOUT}s"; exit 1; }
        sleep 5
    done
    echo "Server up after $(( SECONDS - START ))s"

    OUT_DIR="$RUN_DIR" bash "$SCRIPT_DIR/bench_qwen.sh" "$MODE" "$CONC" || echo "WARNING: CONC=$CONC failed"
    RUN_DIRS+=("$RUN_DIR")
done

bash "$SCRIPT_DIR/kill_qwen.sh"
python3 "$SCRIPT_DIR/agentx_metrics.py" "${RUN_DIRS[@]}" --num-gpus "$NUM_GPUS" | tee "$SWEEP_DIR/summary.md"
