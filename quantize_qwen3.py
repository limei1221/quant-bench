import argparse
import json
import os
import time

import llmcompressor
import torch
from compressed_tensors.offload import dispatch_model
from datasets import load_dataset
from huggingface_hub import snapshot_download
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.utils import load_context
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("scheme", choices=["W4A16", "W4A16_ASYM", "W8A8", "FP8_DYNAMIC", "FP8_BLOCK"],
                    help="W4A16: int4 weights (symmetric); W4A16_ASYM: int4 weights with zero points; W8A8: int8 weights + int8 activations; "
                         "FP8_DYNAMIC: fp8 weights (per channel) + fp8 activations (dynamic per token); "
                         "FP8_BLOCK: fp8 weights (128x128 blocks) + fp8 activations (dynamic per 128-group); FP8 needs no calibration data")
parser.add_argument("--n", type=int, default=512,
                    help="number of calibration samples")
parser.add_argument("--max-len", type=int, default=2048,
                    help="max tokens per calibration sample")
parser.add_argument("--method", choices=["gptq", "awq"], default="gptq",
                    help="gptq (default) or awq (activation-aware scaling, then round-to-nearest); "
                         "awq is for the W4A16 schemes only; FP8 schemes always use round-to-nearest")
parser.add_argument("--observer", default=None,
                    help="weight observer override, e.g. imatrix_mse (default: the llm-compressor "
                         "preset's observer, memoryless_minmax in 0.15)")
args = parser.parse_args()
fp8 = args.scheme.startswith("FP8")
if args.method == "awq" and (args.scheme == "W8A8" or fp8):
    parser.error("--method awq is only supported for W4A16 / W4A16_ASYM")

base = "Qwen/Qwen3-8B"
n, max_len = args.n, args.max_len
if args.method == "awq":
    tag = args.scheme.replace("_", "-") + "-AWQ"
else:
    tag = {"W4A16": "W4A16-G128", "W4A16_ASYM": "W4A16-ASYM-G128",
           "W8A8": "W8A8-Dynamic-Per-Token", "FP8_DYNAMIC": "FP8-Dynamic",
           "FP8_BLOCK": "FP8-Block"}[args.scheme]
out = f"./models/Qwen3-8B-{tag}" + (f"-{args.observer}" if args.observer else "")

# Download (or verify the cache) up front so no timed phase includes it.
t = time.perf_counter()
base = snapshot_download(base)
print(f"[time] model download/cache check: {time.perf_counter() - t:.1f}s (not counted)")

timings = {}
tokenizer = AutoTokenizer.from_pretrained(base)

if not fp8:  # FP8 schemes need no calibration data
    t = time.perf_counter()
    calib = load_dataset(
        "HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{n}]"
    ).shuffle(seed=42)

    def tokenize(row):
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        return tokenizer(
            text, padding=False, truncation=True,
            max_length=max_len, add_special_tokens=False,
        )

    calib = calib.map(tokenize, remove_columns=calib.column_names)
    timings["calibration data (incl. dataset download)"] = time.perf_counter() - t
    n_tokens = sum(len(ids) for ids in calib["input_ids"])
    print(f"Calibration: {len(calib)} samples, {n_tokens:,} tokens")

t = time.perf_counter()
with load_context():
    model = AutoModelForCausalLM.from_pretrained(base)
timings["model load (from local cache)"] = time.perf_counter() - t
gptq = GPTQModifier(targets="Linear", scheme=args.scheme, ignore=["lm_head"],
                    weight_observer=args.observer)
recipe = gptq
if fp8:
    # Round-to-nearest fp8 weights; activation scales are computed at run time.
    from llmcompressor.modifiers.quantization import QuantizationModifier
    recipe = QuantizationModifier(targets="Linear", scheme=args.scheme, ignore=["lm_head"],
                                  weight_observer=args.observer)
elif args.method == "awq":
    # AWQ: search per-channel scales on the calibration data (Qwen3 mappings come from
    # llm-compressor's registry), then quantize with round-to-nearest. No GPTQ.
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    recipe = [AWQModifier(duo_scaling=True),
              QuantizationModifier(targets="Linear", scheme=args.scheme, ignore=["lm_head"],
                                   weight_observer=args.observer)]
elif args.scheme == "W8A8":
    try:
        from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
    except ImportError:  # older llm-compressor releases
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
    recipe = [SmoothQuantModifier(smoothing_strength=0.8), gptq]

t = time.perf_counter()
if fp8:
    oneshot(model=model, recipe=recipe)
else:
    oneshot(
        model=model,
        dataset=calib,
        recipe=recipe,
        max_seq_length=max_len,
        num_calibration_samples=n,
    )
timings["quantize (oneshot)"] = time.perf_counter() - t

t = time.perf_counter()
model.save_pretrained(out, save_compressed=True)
tokenizer.save_pretrained(out)
timings["save"] = time.perf_counter() - t
print(f"Saved {out}")
# Peak GPU memory of the timed run, read before dispatch_model puts the whole model on the GPU.
peak_gib = sum(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / 2**30

# Confirm generations of the quantized model look sane (not timed).
dispatch_model(model)
sample = tokenizer("Hello my name is", return_tensors="pt").to(model.device)
output = model.generate(**sample, max_new_tokens=100)
print("\n========== SAMPLE GENERATION ==========")
print(tokenizer.decode(output[0]))
print("=======================================\n")

method = "rtn" if fp8 else args.method
print(f"\n[time] {args.scheme} ({method.upper()}) runtime, model download excluded:")
for name, secs in timings.items():
    print(f"  {name:<45} {secs / 60:6.1f} min")
print(f"  {'total':<45} {sum(timings.values()) / 60:6.1f} min")


def weights_gib(d):
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".safetensors")) / 2**30


# Summary for the README table (verify/report.py).
summary = {
    "model": os.path.basename(out), "scheme": args.scheme, "observer": args.observer,
    "method": ("SmoothQuant + GPTQ" if args.scheme == "W8A8" else
               "RTN" if fp8 else {"gptq": "GPTQ", "awq": "AWQ + RTN"}[args.method]),
    "calib_samples": None if fp8 else len(calib), "calib_tokens": None if fp8 else n_tokens,
    "max_len": None if fp8 else max_len,
    "timings_s": timings, "total_s": sum(timings.values()), "peak_gpu_mem_gib": peak_gib,
    "weights_gib": weights_gib(out), "bf16_weights_gib": weights_gib(base),
    "gpu": torch.cuda.get_device_name(0), "llmcompressor": llmcompressor.__version__,
}
os.makedirs("results/quantize", exist_ok=True)
with open(f"results/quantize/{summary['model']}.json", "w") as f:
    json.dump(summary, f, indent=1)
