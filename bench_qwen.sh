#!/bin/bash
# AgentX (InferenceX agentic replay) at one concurrency against a running server.
# InferenceX restarts the server before every concurrency point; bench_qwen_sweep.sh does that.
# Usage: bash bench_qwen.sh [fast|full] [concurrency]
#   fast: 1200 s profile, 1 warmup request per lane (InferenceX "agentx-fast")
#   full: 3600 s profile, 10 warmup requests per lane (agentx preset defaults)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

MODE="${1:-fast}"
CONC="${2:-16}"

AGENTX="$AGENTX_VENV/bin/agentx"
[ -x "$AGENTX" ] || AGENTX=agentx

case "$MODE" in
    fast) MODE_ARGS=(--benchmark-duration 1200 --warmup-requests-per-lane 1) ;;
    full) MODE_ARGS=(--benchmark-duration 3600 --warmup-requests-per-lane 10) ;;
    *) echo "ERROR: mode must be fast or full, got '$MODE'"; exit 1 ;;
esac

OUT_DIR="${OUT_DIR:-results_agentx_${MODE}_c${CONC}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

curl -sf "http://localhost:$PORT/health" > /dev/null || {
    echo "ERROR: Server not running on port $PORT"
    exit 1
}

# below uvicorn's 5 s keep-alive, so the client never reuses a connection the server closed
export AIPERF_HTTP_KEEPALIVE_TIMEOUT="${AIPERF_HTTP_KEEPALIVE_TIMEOUT:-4}"

"$AGENTX" profile \
    --url "http://127.0.0.1:$PORT" --endpoint /v1/chat/completions \
    --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
    --tokenizer-trust-remote-code \
    --concurrency "$CONC" \
    --public-dataset "$AGENTX_DATASET" \
    "${MODE_ARGS[@]}" \
    --server-metrics "http://127.0.0.1:$PORT/metrics" \
    --ui simple \
    --output-artifact-dir "$OUT_DIR/aiperf_artifacts" 2>&1 | tee "$OUT_DIR/aiperf.log"

python3 "$SCRIPT_DIR/agentx_metrics.py" "$OUT_DIR" --num-gpus "$NUM_GPUS" | tee "$OUT_DIR/summary.md"
