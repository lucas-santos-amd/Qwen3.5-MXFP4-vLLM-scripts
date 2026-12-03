#!/bin/bash
# serve_qwen.sh plus the torch profiler, so both servers always share one config
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

exec bash "$SCRIPT_DIR/serve_qwen.sh" \
    --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$TRACE_DIR\", \"torch_profiler_with_stack\": false}"
