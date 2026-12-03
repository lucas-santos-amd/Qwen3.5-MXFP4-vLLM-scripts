#!/bin/bash
# agentx-harness ships its own aiperf package and needs Python 3.11-3.13, so it
# gets a venv of its own instead of sharing the vLLM environment
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/config.sh"

python3 -m venv "$AGENTX_VENV"
"$AGENTX_VENV/bin/pip" install --upgrade pip
"$AGENTX_VENV/bin/pip" install "agentx-harness==$AGENTX_VERSION"
"$AGENTX_VENV/bin/agentx" --version
