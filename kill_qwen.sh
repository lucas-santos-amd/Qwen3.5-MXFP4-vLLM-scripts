#!/bin/bash
# -i because worker processes get renamed; match the vllm server, its TP workers,
# and multiprocessing children that carry no recognisable name. "vllm serve"
# rather than "vllm" so this repo's own path (*-vLLM-scripts) is not matched
pkill -9 -if "vllm serve|EngineCore|VLLM::|spawn_main|resource_tracker"

max_vram_pct() {
    amd-smi metric --mem-usage --json | python3 -c '
import json, sys

def walk(node):
    if isinstance(node, dict):
        if "used_vram" in node and "total_vram" in node:
            yield node
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk(value)

def number(field):
    return float(field["value"] if isinstance(field, dict) else field)

pcts = [100 * number(m["used_vram"]) / number(m["total_vram"]) for m in walk(json.load(sys.stdin))]
print(int(max(pcts)) if pcts else 100)
'
}

for _ in $(seq 120); do
    [ "$(max_vram_pct)" -lt 5 ] && break
    sleep 5
done
amd-smi metric --mem-usage
