"""Markdown tables for README.md:
  quantization - from results/quantize/<model>.json (written by quantize_qwen3.py)
  vllm_eval    - from results/vllm_eval_<label>.json (written by verify/run_vllm_eval.sh)

Usage: python3 verify/report.py            print the tables
       python3 verify/report.py --readme   also replace each table between its markers in README.md
"""
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = {
    "bf16": "Qwen3-8B (BF16)",
    "w4a16": "W4A16 (GPTQ)",
    "w4a16_asym_awq": "W4A16_ASYM (AWQ)",
    "w8a8": "W8A8 (INT8)",
    "fp8_dynamic": "FP8_DYNAMIC",
    "fp8_block": "FP8_BLOCK",
    "ref_awq": "Qwen3-8B-AWQ (official)",
    "ref_fp8": "Qwen3-8B-FP8 (official)",
}
QUANT_ORDER = ["Qwen3-8B-W4A16-G128", "Qwen3-8B-W4A16-ASYM-AWQ", "Qwen3-8B-W8A8-Dynamic-Per-Token",
               "Qwen3-8B-FP8-Dynamic", "Qwen3-8B-FP8-Block"]


def quant_table():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, "results/quantize/*.json")):
        r = json.load(open(path))
        runs[r["model"]] = r
    if not runs:
        return None
    order = [m for m in QUANT_ORDER if m in runs] + sorted(m for m in runs if m not in QUANT_ORDER)
    bf16 = next(iter(runs.values()))["bf16_weights_gib"]
    rows = ["| Model | Method | Calibration | Quantize time | Peak GPU memory | Weights on disk | vs BF16 |",
            "|---|---|---|---|---|---|---|",
            f"| Qwen3-8B (BF16) | — | — | — | — | {bf16:.2f} GiB | 100% |"]
    for m in order:
        r = runs[m]
        calib = (f"{r['calib_samples']} × ≤{r['max_len']} tokens ({r['calib_tokens'] / 1e6:.2f}M)"
                 if r["calib_samples"] else "none")
        rows.append(f"| {m} | {r['method']} | {calib} | {r['total_s'] / 60:.1f} min | "
                    f"{r['peak_gpu_mem_gib']:.1f} GiB | {r['weights_gib']:.2f} GiB | "
                    f"{r['weights_gib'] / bf16:.0%} |")
    envs = sorted({f"{r['gpu']}, llm-compressor {r['llmcompressor']}" for r in runs.values()})
    rows += ["", f"Measured on {'; '.join(envs)}. Quantize time excludes the model download; "
                 "peak GPU memory is PyTorch's peak allocation during the run."]
    return "\n".join(rows)


def vllm_table():
    results = {}
    for label in NAMES:
        path = os.path.join(ROOT, f"results/vllm_eval_{label}.json")
        if os.path.exists(path):
            results[label] = json.load(open(path))
    if not results:
        return None
    base = results.get("bf16", {}).get("ppl")
    rows = ["| Model | WikiText-2 perplexity ↓ | vs BF16 |",
            "|---|---|---|"]
    for label, r in results.items():
        delta = f"{(r['ppl'] / base - 1) * 100:+.1f}%" if base and label != "bf16" else "—"
        rows.append(f"| {NAMES[label]} | {r['ppl']:.3f} | {delta} |")
    return "\n".join(rows)


tables = {"quantization": quant_table(), "vllm_eval": vllm_table()}
for name, table in tables.items():
    print(f"## {name}\n{table or '(no results yet)'}\n")

if "--readme" in sys.argv:
    path = os.path.join(ROOT, "README.md")
    text = open(path).read()
    for name, table in tables.items():
        begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
        if table is None:
            continue
        if begin not in text or end not in text:
            sys.exit(f"README.md has no {begin} ... {end} markers")
        head, rest = text.split(begin, 1)
        text = f"{head}{begin}\n{table}\n{end}{rest.split(end, 1)[1]}"
    open(path, "w").write(text)
    print("README.md updated")
