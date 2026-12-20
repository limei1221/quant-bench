## Quantization Benchmark

This project use [llm-compressor](https://github.com/vllm-project/llm-compressor) to quantize [Qwen-8B](https://huggingface.co/Qwen/Qwen3-8B) to INT4 (W4A16), INT8 (W8A8) and FP8 (W8A8), test the model quality using [lm_eval](https://github.com/eleutherai/lm-evaluation-harness), then run benchmark using [vllm](https://github.com/vllm-project/vllm) to see what kind of workload each model fits.

### Setup

One virtual environment in the repo (`.venv/`), used by every script. llmcompressor 0.15.0 is the newest release that shares `compressed-tensors` 0.20.1 with vllm 0.35.0.

```bash
uv venv .venv --python 3.12
uv pip install --no-cache -p .venv vllm==0.35.0 llmcompressor==0.15.0 "lm_eval[vllm]==0.4.13" --torch-backend=auto
source .venv/bin/activate
```

### Quantization

| Scheme | Weights | Activations | Method |
|---|---|---|---|
| **W4A16** | INT4, symmetric, one scale per group of 128 | BF16 | GPTQ |
| **W4A16_ASYM** | INT4, asymmetric (scale + zero point) per group of 128 | BF16 | AWQ scaling, then round-to-nearest |
| **W8A8** | INT8, symmetric, one scale per output channel | INT8, scaled per token at run time | SmoothQuant (strength 0.8), then GPTQ |
| **FP8_DYNAMIC** | FP8 (E4M3), symmetric, one scale per output channel | FP8 (E4M3), scaled per token at run time | Round-to-nearest |
| **FP8_BLOCK** | FP8 (E4M3), symmetric, one scale per 128×128 block | FP8 (E4M3), scaled per group of 128 at run time | Round-to-nearest |

In every model, all `Linear` layers are quantized except `lm_head`, which stays in BF16. GPTQ, AWQ and SmoothQuant calibrate on 512 `ultrachat_200k` samples of up to 2048 tokens; the FP8 schemes need no calibration data.

Quantize Qwen3-8B to W4A16 using GPTQ:
```bash
python -u quantize_qwen3.py W4A16
```

Quantize Qwen3-8B to W4A16 using AWQ:
```bash
python -u quantize_qwen3.py W4A16_ASYM --method awq
```

Quantize Qwen3-8B to INT8 W8A8:
```bash
python -u quantize_qwen3.py W8A8
```

Quantize Qwen3-8B to FP8 W8A8 (per-channel weights):
```bash
python -u quantize_qwen3.py FP8_DYNAMIC
```

Quantize Qwen3-8B to FP8 W8A8 (128×128 block weights, same layout as the official Qwen3-8B-FP8):
```bash
python -u quantize_qwen3.py FP8_BLOCK
```

FP8 needs an NVIDIA GPU with compute capability 8.9+ (Ada Lovelace or Hopper).

Each run writes `results/quantize/<model>.json`; `python verify/report.py --readme` turns them into this table:

<!-- quantization:begin -->
_Not run yet._
<!-- quantization:end -->

### Quick check

WikiText-2 perplexity (80 windows of 2048 tokens) for 8 models: BF16, every quantized model, and two official Qwen3-8B quantized models:
- [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ)
- [Qwen3-8B-FP8](https://huggingface.co/Qwen/Qwen3-8B-FP8)

A few minutes per model, so run it before the full lm_eval suite.

```bash
verify/run_vllm_eval.sh                 # all models; or pass labels, e.g. verify/run_vllm_eval.sh bf16 fp8_block
python verify/report.py --readme       # -> table below
```

<!-- vllm_eval:begin -->
_Not run yet._
<!-- vllm_eval:end -->

### Evaluate

Evaluate model quality using lm_eval: MMLU-Redux and GPQA Diamond in non-thinking mode (greedy), AIME24 and AIME25 in thinking mode (one sample per problem). The AIME score pools both years into one 60-problem score; `score_thinking.py` also reports each year.

Run it on 4 models: BF16, W4A16_ASYM (AWQ), W8A8 (INT8) and FP8_BLOCK.

```bash
eval/run_lm_eval.sh Qwen/Qwen3-8B                            bf16
eval/run_lm_eval.sh ./models/Qwen3-8B-W4A16-ASYM-AWQ         w4a16_asym_awq
eval/run_lm_eval.sh ./models/Qwen3-8B-W8A8-Dynamic-Per-Token w8a8
eval/run_lm_eval.sh ./models/Qwen3-8B-FP8-Block              fp8_block
python eval/score_thinking.py    # -> results/lm_eval/thinking_scored.json
```

### Serving Benchmark

Serve BF16, W4A16_ASYM (AWQ), W8A8 (INT8) and FP8_BLOCK with vllm at request rates 1, 4, 8, 16, 24, 32 and inf (requests/s). Rate 1 measures latency at light load, inf measures peak throughput, and the rates in between show where each model saturates on an H100.

```bash
bench/run_bench.sh Qwen/Qwen3-8B                            bf16           "1 4 8 16 24 32 inf"
bench/run_bench.sh ./models/Qwen3-8B-W4A16-ASYM-AWQ         w4a16_asym_awq "1 4 8 16 24 32 inf"
bench/run_bench.sh ./models/Qwen3-8B-W8A8-Dynamic-Per-Token w8a8           "1 4 8 16 24 32 inf"
bench/run_bench.sh ./models/Qwen3-8B-FP8-Block              fp8_block      "1 4 8 16 24 32 inf"
python bench/summarize.py                 # -> results/bench/summary.csv
```
