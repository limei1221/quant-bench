## Quantization Benchmark

This project quantizes [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) to INT4 (W4A16), INT8 and FP8 (both W8A8) with [llm-compressor](https://github.com/vllm-project/llm-compressor), measures each model's quality with WikiText-2 perplexity and [lm_eval](https://github.com/eleutherai/lm-evaluation-harness), and benchmarks serving with [vLLM](https://github.com/vllm-project/vllm) to show which workloads each model suits.

All results were measured on one NVIDIA H100 80GB HBM3 (compute capability 9.0), driver 595.91.07, with Python 3.12.16 and PyTorch 2.14.0 built for CUDA 13.2.

FP8 compute needs an NVIDIA GPU with compute capability 8.9+ (Ada Lovelace, Hopper or Blackwell). On older GPUs vLLM runs FP8 checkpoints as weight-only FP8, so the FP8 speedups in this README won't carry over.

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

Quantize Qwen3-8B to W4A16 using AWQ (INT4 asymmetric, group size 128, same scheme as the official Qwen3-8B-AWQ):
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

Quantize Qwen3-8B to FP8 W8A8 (128×128 block weights, same scheme as the official Qwen3-8B-FP8):
```bash
python -u quantize_qwen3.py FP8_BLOCK
```

Each run writes `results/quantize/<model>.json`; `python verify/report.py` prints them as this table:

| Model | Method | Calibration | Quantize time | Peak GPU memory | Weights on disk | vs BF16 |
|---|---|---|---|---|---|---|
| Qwen3-8B (BF16) | — | — | — | — | 15.26 GiB | 100% |
| Qwen3-8B-W4A16-G128 | GPTQ | 512 × ≤2048 tokens (0.57M) | 6.4 min | 4.9 GiB | 5.65 GiB | 37% |
| Qwen3-8B-W4A16-ASYM-AWQ | AWQ + RTN | 512 × ≤2048 tokens (0.57M) | 11.7 min | 33.3 GiB | 5.68 GiB | 37% |
| Qwen3-8B-W8A8-Dynamic-Per-Token | SmoothQuant + GPTQ | 512 × ≤2048 tokens (0.57M) | 7.7 min | 4.6 GiB | 8.79 GiB | 58% |
| Qwen3-8B-FP8-Dynamic | RTN | none | 0.2 min | 2.9 GiB | 8.79 GiB | 58% |
| Qwen3-8B-FP8-Block | RTN | none | 0.2 min | 2.9 GiB | 8.79 GiB | 58% |

Quantize time excludes the model download; peak GPU memory is PyTorch's peak allocation during the run.

### Quick check

WikiText-2 perplexity (80 windows of 2048 tokens) for 8 models: Qwen3-8B (BF16), every quantized model, and two official Qwen3-8B quantized models:
- [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ)
- [Qwen3-8B-FP8](https://huggingface.co/Qwen/Qwen3-8B-FP8)

A few minutes per model, so run it before the full lm_eval suite.

```bash
verify/run_vllm_eval.sh                 # all models; or pass labels, e.g. verify/run_vllm_eval.sh bf16 fp8_block
python verify/report.py                 # -> table below
```

| Model | WikiText-2 perplexity ↓ | vs BF16 |
|---|---|---|
| Qwen3-8B (BF16) | 9.357 | — |
| Qwen3-8B-AWQ (official) | 9.829 | +5.0% |
| Qwen3-8B-W4A16-G128 | 9.777 | +4.5% |
| Qwen3-8B-W4A16-ASYM-AWQ | 9.706 | +3.7% |
| Qwen3-8B-W8A8-Dynamic-Per-Token | 9.229 | -1.4% |
| Qwen3-8B-FP8-Dynamic | 9.448 | +1.0% |
| Qwen3-8B-FP8-Block | 9.450 | +1.0% |
| Qwen3-8B-FP8 (official) | 9.459 | +1.1% |

### Evaluate

Evaluate model quality using lm_eval: MMLU-Redux and GPQA Diamond in non-thinking mode (greedy), AIME24 and AIME25 in thinking mode (one sample per problem). The AIME score pools both years into one 60-problem score; `score_thinking.py` also reports each year.

Run it on 4 models: Qwen3-8B (BF16), Qwen3-8B-W4A16-ASYM-AWQ, Qwen3-8B-W8A8-Dynamic-Per-Token and Qwen3-8B-FP8-Block.

```bash
eval/run_lm_eval.sh Qwen/Qwen3-8B                            bf16
eval/run_lm_eval.sh ./models/Qwen3-8B-W4A16-ASYM-AWQ         w4a16_asym_awq
eval/run_lm_eval.sh ./models/Qwen3-8B-W8A8-Dynamic-Per-Token w8a8
eval/run_lm_eval.sh ./models/Qwen3-8B-FP8-Block              fp8_block
python eval/score_thinking.py    # -> results/lm_eval/thinking_scored.json
```

| Model | MMLU-Redux (Non-Thinking) ↑ | GPQA Diamond (Non-Thinking) ↑ | AIME24 (Thinking) ↑ | AIME25 (Thinking) ↑ | AIME pooled (Thinking) ↑ |
|---|---|---|---|---|---|
| Qwen3-8B (BF16) | 75.67 ± 0.56 | 43.43 ± 3.53 | 76.67 ± 7.85 | 70.00 ± 8.51 | 73.33 ± 5.76 |
| Qwen3-8B-W4A16-ASYM-AWQ | **74.37 ± 0.57** | 41.92 ± 3.52 | 73.33 ± 8.21 | 70.00 ± 8.51 | 71.67 ± 5.87 |
| Qwen3-8B-W8A8-Dynamic-Per-Token | 75.82 ± 0.56 | 50.00 ± 3.56 | 73.33 ± 8.21 | 63.33 ± 8.95 | 68.33 ± 6.06 |
| Qwen3-8B-FP8-Block | 75.38 ± 0.56 | 47.98 ± 3.56 | 73.33 ± 8.21 | 63.33 ± 8.95 | 68.33 ± 6.06 |

Accuracy in %, ± one standard error. MMLU-Redux: 5,330 questions; GPQA Diamond: 198; AIME24 and AIME25: 30 each, one sample per problem. Every model saw identical prompts. Bold marks a significant difference from Qwen3-8B (BF16): p < 0.05 in a paired McNemar test on the same questions.

- **The 8-bit models match Qwen3-8B (BF16).** On MMLU-Redux, the largest benchmark, Qwen3-8B-W8A8-Dynamic-Per-Token is +0.15 and Qwen3-8B-FP8-Block −0.28 points from Qwen3-8B (BF16). A paired test on the same questions (McNemar) finds no significant difference (p = 0.64 and 0.30), and Qwen3-8B-W8A8-Dynamic-Per-Token vs Qwen3-8B-FP8-Block is not separable either (+0.43, p = 0.19). Qwen3-8B-W4A16-ASYM-AWQ's 1.3-point drop on MMLU-Redux is the only significant change in the table (p < 0.001).
- **The 8-bit lead on GPQA Diamond is not significant.** Qwen3-8B-W8A8-Dynamic-Per-Token and Qwen3-8B-FP8-Block score 6.6 and 4.5 points above Qwen3-8B (BF16), but neither gap passes a paired test (p = 0.08 and 0.23). The scores partly follow how often a model ends without an extractable answer within 2,048 tokens: the 8-bit models fail least (20 and 17 of 198), Qwen3-8B (BF16) fails on 23, and Qwen3-8B-W4A16-ASYM-AWQ fails most (36) and scores lowest.
- **AIME is too small to rank the models.** All three quantized models solve 1–3 fewer of the 60 problems than Qwen3-8B (BF16), each gap within about one standard error of the paired difference (p ≥ 0.5). Ranking them on AIME would need several samples per problem.

### Serving Benchmark

Serve Qwen3-8B (BF16), Qwen3-8B-W4A16-ASYM-AWQ, Qwen3-8B-W8A8-Dynamic-Per-Token and Qwen3-8B-FP8-Block with vllm at request rates 1, 4, 8, 16, 24, 32 and inf (requests/s). Rate 1 measures latency at light load, inf measures peak throughput, and the rates in between show where each model saturates on an H100.

```bash
bench/run_bench.sh Qwen/Qwen3-8B                            bf16           "1 4 8 16 24 32 inf"
bench/run_bench.sh ./models/Qwen3-8B-W4A16-ASYM-AWQ         w4a16_asym_awq "1 4 8 16 24 32 inf"
bench/run_bench.sh ./models/Qwen3-8B-W8A8-Dynamic-Per-Token w8a8           "1 4 8 16 24 32 inf"
bench/run_bench.sh ./models/Qwen3-8B-FP8-Block              fp8_block      "1 4 8 16 24 32 inf"
python bench/summarize.py                 # -> results/bench/summary.csv
python bench/plot_bench.py                # -> results/bench/{throughput,ttft,tpot}.png
```

Each cell lists rates **1 / 16 / 24 / inf** req/s; peak GPU memory is the highest across them. The full sweep (1, 4, 8, 16, 24, 32 and inf) is in `results/bench/summary.csv`.

| Model | Output throughput (tok/s) ↑ | TTFT p50 (ms) ↓ | TTFT p99 (ms) ↓ | TPOT p50 (ms) ↓ | TPOT p99 (ms) ↓ | Peak GPU memory (MiB) |
|---|---|---|---|---|---|---|
| Qwen3-8B (BF16) | 254 / 3,934 / 5,159 / 5,306 | 47 / 80 / 513 / 19,054 | 60 / 196 / 3,966 / 42,635 | 6.87 / 16.49 / 45.97 / 45.81 | 7.31 / 22.49 / 47.58 / 47.08 | 73,547 |
| Qwen3-8B-W4A16-ASYM-AWQ | 254 / 3,941 / 4,990 / 4,988 | 49 / 93 / 1,357 / 20,678 | 60 / 223 / 5,638 / 45,625 | 5.08 / 18.02 / 48.44 / 48.40 | 5.51 / 24.56 / 49.41 / 49.49 | 73,493 |
| Qwen3-8B-W8A8-Dynamic-Per-Token | 254 / 3,984 / 5,704 / 6,775 | 42 / 61 / 102 / 14,582 | 50 / 134 / 188 / 32,750 | 4.88 / 10.70 / 23.66 / 35.41 | 5.23 / 14.68 / 29.05 / 36.08 | 73,545 |
| Qwen3-8B-FP8-Block | 254 / 3,987 / 5,719 / 6,695 | 40 / 55 / 96 / 14,641 | 56 / 120 / 182 / 33,253 | 4.70 / 10.05 / 20.43 / 36.15 | 4.99 / 13.83 / 28.27 / 36.84 | 73,719 |

Random prompts of 1,024 input and 256 output tokens; 200–1,000 requests per rate (1,000 at inf); vLLM with `--gpu-memory-utilization 0.90`, `--max-num-seqs 256`, `--max-num-batched-tokens 8192` and no prefix caching. TTFT is time to first token, TPOT time per output token after the first. No request failed.

![Output throughput vs request rate](results/bench/throughput.png)
![TTFT p50 and p99 vs request rate](results/bench/ttft.png)
![TPOT p50 and p99 vs request rate](results/bench/tpot.png)

Peak GPU memory is sampled with nvidia-smi every 100 ms; vLLM reserves 90% of the GPU up front, so it is about the same for every model; the table below shows how that memory is split between weights and KV cache.

| Model | Weights (GiB) | KV cache (GiB) | KV cache (tokens) |
|---|---|---|---|
| Qwen3-8B (BF16) | 15.27 | 54.47 | 392,192 |
| Qwen3-8B-W4A16-ASYM-AWQ | 5.78 | 63.93 | 460,288 |
| Qwen3-8B-W8A8-Dynamic-Per-Token | 8.80 | 60.93 | 439,296 |
| Qwen3-8B-FP8-Block | 8.80 | 60.93 | 438,272 |

- **The 8-bit models are fastest at every load.** Qwen3-8B-W8A8-Dynamic-Per-Token reaches 6,775 output tok/s at rate inf and Qwen3-8B-FP8-Block 6,695, 28% and 26% above the 5,306 of Qwen3-8B (BF16), because their INT8 and FP8 kernels (`CutlassInt8ScaledMMLinearKernel` and `FlashInferFp8DeepGEMMDynamicBlockScaledKernel`) run the matrix multiplies on 8-bit tensor cores. At rate 24, where Qwen3-8B (BF16) already queues (TTFT p50 513 ms), both still answer in about 100 ms. Qwen3-8B-FP8-Block has the lowest median TTFT and TPOT up to rate 24; at rate 1 its TPOT p50 is 4.70 ms, 32% below Qwen3-8B (BF16).
- **Qwen3-8B-W4A16-ASYM-AWQ only helps at light load.** Its 4-bit weights cut TPOT by 26% at rate 1, but from rate 16 its TPOT p50 is 9% higher than Qwen3-8B (BF16) and its peak throughput is 6% lower (4,988 tok/s). Its kernel (`MacheteLinearKernel`) unpacks the weights and still multiplies in BF16, so the smaller weights stop paying off once the GPU is compute-bound.
- **The extra KV cache from smaller weights does not matter at these settings.** Even the 392,192 tokens of Qwen3-8B (BF16) hold about 306 requests of 1,280 tokens, more than the 256 that `--max-num-seqs` allows, so peak throughput is set by compute, not memory. Qwen3-8B-W4A16-ASYM-AWQ's larger KV cache (460,288 tokens) would pay off only with longer contexts or a higher concurrency limit.
