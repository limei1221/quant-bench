"""Collect vllm bench serve results into a CSV and a Markdown table.

Usage: python3 bench/summarize.py [labels...]   (default: every label in README)
Reads  results/bench/<label>/rate_<r>.json, gpumem_rate_<r>.csv, logs/bench_server_<label>.log
Writes results/bench/summary.csv and prints a Markdown table.
"""
import csv
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
LABELS = sys.argv[1:] or ["bf16", "w4a16_asym_awq", "w8a8", "fp8_block"]
RATES = ["1", "4", "8", "16", "24", "32", "inf"]


def server_info(label):
    log = open(os.path.join(ROOT, f"logs/bench_server_{label}.log"), errors="ignore").read()

    def find(pat, cast=float):
        m = re.search(pat, log)
        return cast(m.group(1).replace(",", "")) if m else None

    return {
        "weights_gib": find(r"Model loading took ([0-9.]+) GiB"),
        "kv_cache_gib": find(r"Available KV cache memory: ([0-9.]+) GiB"),
        "kv_cache_tokens": find(r"GPU KV cache size: ([0-9,]+) tokens", int),
        "kv_cache_dtype": (re.search(r"kv_cache_dtype=(\w+)", log) or [None, None])[1],
    }


def peak_mem(path):
    vals = []
    for line in open(path):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            vals.append(int(parts[1]))
    return max(vals) if vals else None


rows = []
for label in LABELS:
    info = server_info(label)
    for r in RATES:
        path = os.path.join(ROOT, f"results/bench/{label}/rate_{r}.json")
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        rows.append({
            "model": label,
            "rate": r,
            "completed": d["completed"],
            "failed": d.get("failed", 0),
            "duration_s": round(d["duration"], 1),
            "req_per_s": round(d["request_throughput"], 2),
            "output_tok_s": round(d["output_throughput"], 1),
            "total_tok_s": round(d["total_token_throughput"], 1),
            "p50_ttft_ms": round(d["p50_ttft_ms"], 1),
            "p99_ttft_ms": round(d["p99_ttft_ms"], 1),
            "p50_tpot_ms": round(d["p50_tpot_ms"], 2),
            "p99_tpot_ms": round(d["p99_tpot_ms"], 2),
            "p50_itl_ms": round(d["p50_itl_ms"], 2),
            "p99_e2el_ms": round(d["p99_e2el_ms"], 1),
            "max_concurrent": d.get("max_concurrent_requests"),
            "peak_gpu_mib": peak_mem(os.path.join(ROOT, f"results/bench/{label}/gpumem_rate_{r}.csv")),
            **info,
        })

out = os.path.join(ROOT, "results/bench/summary.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out} ({len(rows)} rows)\n")

cols = ["model", "rate", "completed", "output_tok_s", "total_tok_s", "p50_ttft_ms", "p99_ttft_ms",
        "p50_tpot_ms", "p99_tpot_ms", "peak_gpu_mib", "max_concurrent"]
print("| " + " | ".join(cols) + " |")
print("|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(str(r[c]) for c in cols) + " |")

print("\n| model | weights (GiB) | KV cache (GiB) | KV cache (tokens) | kv_cache_dtype |")
print("|---|---|---|---|---|")
for label in LABELS:
    i = next(r for r in rows if r["model"] == label)
    print(f"| {label} | {i['weights_gib']} | {i['kv_cache_gib']} | {i['kv_cache_tokens']:,} | {i['kv_cache_dtype']} |")
