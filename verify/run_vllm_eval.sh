#!/bin/bash
# Quick vLLM check (verify/vllm_eval.py: WikiText-2 perplexity) for BF16,
# every quantized model and the official Qwen3-8B-AWQ / -FP8, identical settings for each.
#
# Usage: verify/run_vllm_eval.sh [label ...]   (default: every label in LABELS)
# Output: results/vllm_eval_<label>.json, logs/vllm_eval_<label>.log
set -euo pipefail
cd "$(dirname "$0")/.."

TEXT=data/wikitext2_test.txt
LABELS=(bf16 w4a16 w4a16_asym_awq w8a8 fp8_dynamic fp8_block ref_awq ref_fp8)

model_for() {
  case $1 in
    bf16)           echo Qwen/Qwen3-8B ;;
    w4a16)          echo ./models/Qwen3-8B-W4A16-G128 ;;
    w4a16_asym_awq) echo ./models/Qwen3-8B-W4A16-ASYM-AWQ ;;
    w8a8)           echo ./models/Qwen3-8B-W8A8-Dynamic-Per-Token ;;
    fp8_dynamic)    echo ./models/Qwen3-8B-FP8-Dynamic ;;
    fp8_block)      echo ./models/Qwen3-8B-FP8-Block ;;
    ref_awq)        echo Qwen/Qwen3-8B-AWQ ;;
    ref_fp8)        echo Qwen/Qwen3-8B-FP8 ;;
    *) echo "unknown label: $1" >&2; return 1 ;;
  esac
}

mkdir -p data logs results
if [[ ! -s $TEXT ]]; then
  python -c "from datasets import load_dataset; d = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test'); open('$TEXT', 'w').write('\n\n'.join(d['text']))"
fi

if [[ $# -gt 0 ]]; then LABELS=("$@"); fi
for label in "${LABELS[@]}"; do
  model=$(model_for "$label")
  if [[ $model == ./* && ! -d $model ]]; then
    echo "[$label] $model not found: run quantize_qwen3.py first, skipping"
    continue
  fi
  echo "[$label] $model"
  python verify/vllm_eval.py "$model" "$TEXT" "results/vllm_eval_$label.json" \
    > "logs/vllm_eval_$label.log" 2>&1
  grep -a "WikiText-2 perplexity" "logs/vllm_eval_$label.log"
done
