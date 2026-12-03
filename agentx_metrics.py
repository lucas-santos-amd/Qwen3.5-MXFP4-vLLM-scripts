"""Summarize AgentX runs: InferenceX metrics plus the `vllm bench serve` ones.

InferenceX (infx/results/agentic/request_metrics.py): interactivity is
1 / percentile(per-request inter-token latency), in output tokens/s per user;
throughput per GPU is (input + output tokens) over the span from the first
request start to the last request end, divided by the number of GPUs.

vllm bench serve: request / output / total token throughput over the same span,
and mean, median and P99 of TTFT, TPOT, ITL and E2EL in ms. TPOT is per request,
(E2EL - TTFT) / (OSL - 1), which AIPerf calls inter_token_latency. ITL pools the
gaps between every streamed chunk (AIPerf's inter_chunk_latency).

Warmup and failed requests are excluded from both.

Usage: python agentx_metrics.py RUN_DIR [RUN_DIR ...] [--num-gpus 2]
"""

import argparse
import json
import math
import re
import statistics
from pathlib import Path


def percentile(data, p):
    if not data:
        return math.nan
    data = sorted(data)
    k = (len(data) - 1) * p / 100
    f = int(k)
    if f + 1 >= len(data):
        return data[f]
    return data[f] + (k - f) * (data[f + 1] - data[f])


def metric(record, key):
    value = record.get("metrics", {}).get(key)
    return value.get("value") if isinstance(value, dict) else value


def positive(values):
    return [v for v in values if isinstance(v, int | float) and math.isfinite(v) and v > 0]


def per_request(records, key):
    return positive(metric(r, key) for r in records)


def pooled(records, key):
    values = []
    for record in records:
        value = metric(record, key)
        values.extend(positive(value if isinstance(value, list) else [value]))
    return values


def load_records(run_dir):
    paths = sorted(Path(run_dir).rglob("profile_export.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no profile_export.jsonl under {run_dir}")
    records, dropped = [], 0
    with open(paths[0]) as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            phase = record.get("metadata", {}).get("benchmark_phase")
            if record.get("error") or (phase is not None and phase != "profiling"):
                dropped += 1
                continue
            records.append(record)
    return paths[0].parent, records, dropped


def submission_valid(artifact_dir):
    path = artifact_dir / "profile_export_aiperf.json"
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("metadata", {}).get("submission_valid")


def latency_stats(name, values_ms):
    return {
        f"mean_{name}_ms": statistics.mean(values_ms) if values_ms else math.nan,
        f"median_{name}_ms": percentile(values_ms, 50),
        f"p99_{name}_ms": percentile(values_ms, 99),
    }


def summarize(run_dir, num_gpus):
    artifact_dir, records, dropped = load_records(run_dir)
    ttft_ms = per_request(records, "time_to_first_token")
    tpot_ms = per_request(records, "inter_token_latency")
    itl_ms = pooled(records, "inter_chunk_latency")
    e2el_ms = per_request(records, "request_latency")
    tpot_s = [v / 1000 for v in tpot_ms]
    ttft_s = [v / 1000 for v in ttft_ms]
    isl = sum(metric(r, "input_sequence_length") or 0 for r in records)
    osl = sum(metric(r, "output_sequence_length") or 0 for r in records)
    starts = [r["metadata"]["request_start_ns"] for r in records if r.get("metadata", {}).get("request_start_ns")]
    ends = [r["metadata"]["request_end_ns"] for r in records if r.get("metadata", {}).get("request_end_ns")]
    duration = (max(ends) - min(starts)) / 1e9 if starts and ends else math.nan
    conc = re.search(r"_c(\d+)_", Path(run_dir).name)
    return {
        "run": Path(run_dir).name,
        "concurrency": int(conc.group(1)) if conc else None,
        "requests": len(records),
        "dropped_requests": dropped,
        "duration_s": duration,
        "num_gpus": num_gpus,
        "submission_valid": submission_valid(artifact_dir),
        # InferenceX
        "p50_interactivity_tok_s_user": 1 / percentile(tpot_s, 50) if tpot_s else math.nan,
        "p90_interactivity_tok_s_user": 1 / percentile(tpot_s, 90) if tpot_s else math.nan,
        "mean_interactivity_tok_s_user": 1 / statistics.mean(tpot_s) if tpot_s else math.nan,
        "p50_ttft_s": percentile(ttft_s, 50),
        "p90_ttft_s": percentile(ttft_s, 90),
        "total_tok_s_per_gpu": (isl + osl) / duration / num_gpus,
        "output_tok_s_per_gpu": osl / duration / num_gpus,
        "input_tok_s_per_gpu": isl / duration / num_gpus,
        # vllm bench serve
        "request_throughput_req_s": len(records) / duration,
        "output_throughput_tok_s": osl / duration,
        "total_token_throughput_tok_s": (isl + osl) / duration,
        "mean_input_tokens": isl / len(records) if records else math.nan,
        "mean_output_tokens": osl / len(records) if records else math.nan,
        **latency_stats("ttft", ttft_ms),
        **latency_stats("tpot", tpot_ms),
        **latency_stats("itl", itl_ms),
        **latency_stats("e2el", e2el_ms),
    }


INFERENCEX_COLUMNS = [
    ("run", "run", "{}"),
    ("conc", "concurrency", "{}"),
    ("requests", "requests", "{}"),
    ("p50 intvty", "p50_interactivity_tok_s_user", "{:.1f}"),
    ("p90 intvty", "p90_interactivity_tok_s_user", "{:.1f}"),
    ("p90 TTFT s", "p90_ttft_s", "{:.2f}"),
    ("total tok/s/GPU", "total_tok_s_per_gpu", "{:.0f}"),
    ("output tok/s/GPU", "output_tok_s_per_gpu", "{:.0f}"),
    ("input tok/s/GPU", "input_tok_s_per_gpu", "{:.0f}"),
    ("valid", "submission_valid", "{}"),
]

VLLM_COLUMNS = [
    ("conc", "concurrency", "{}"),
    ("req/s", "request_throughput_req_s", "{:.2f}"),
    ("output tok/s", "output_throughput_tok_s", "{:.0f}"),
    ("total tok/s", "total_token_throughput_tok_s", "{:.0f}"),
    ("mean ISL", "mean_input_tokens", "{:.0f}"),
    ("mean OSL", "mean_output_tokens", "{:.0f}"),
] + [
    (f"{stat} {name.upper()} ms", f"{stat.lower()}_{name}_ms", "{:.2f}")
    for name in ("ttft", "tpot", "itl", "e2el")
    for stat in ("Mean", "Median", "P99")
]


def print_table(title, columns, rows):
    print(f"\n{title}\n")
    print("| " + " | ".join(name for name, _, _ in columns) + " |")
    print("|" + "---|" * len(columns))
    for row in rows:
        print("| " + " | ".join(fmt.format(row[key]) for _, key, fmt in columns) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--num-gpus", type=int, default=2)
    args = parser.parse_args()

    rows = []
    for run_dir in args.run_dirs:
        row = summarize(run_dir, args.num_gpus)
        (Path(run_dir) / "summary.json").write_text(json.dumps(row, indent=2))
        rows.append(row)
    rows.sort(key=lambda r: (r["concurrency"] is None, r["concurrency"] or 0, r["run"]))

    print_table("InferenceX metrics (interactivity in tok/s/user)", INFERENCEX_COLUMNS, rows)
    print_table("vllm bench serve metrics", VLLM_COLUMNS, rows)


if __name__ == "__main__":
    main()
