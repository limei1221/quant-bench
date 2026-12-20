#!/bin/bash
# Accuracy suite (lm-eval + vLLM) for one model, identical settings for every model.
#
#   call 1, non-thinking, greedy, up to 2048 new tokens:
#       mmlu_redux_generative (0-shot, 5,330 questions),
#       gpqa_diamond_nothink (only if this account can open the gated dataset Idavidrein/gpqa)
#   call 2, thinking mode, Qwen3 card sampling, up to 32k new tokens:
#       aime24_thinking, aime25_thinking (1 sample per problem)
#
# Usage: eval/run_lm_eval.sh <model_path_or_repo> <label> [nothink|think|all]
# Output: results/lm_eval/<label>/, logs/lm_eval_<label>_{nothink,think}.log
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=$1
LABEL=$2
PART=${3:-all}
OUT=(--include_path eval/tasks --apply_chat_template --batch_size auto --seed 0
     --log_samples --output_path "results/lm_eval/$LABEL")

if [[ $PART == all || $PART == nothink ]]; then
  TASKS=mmlu_redux_generative
  # include GPQA only if this account can actually open the gated dataset (a token alone isn't enough)
  if python -c "from huggingface_hub import hf_hub_download as d; d('Idavidrein/gpqa', 'gpqa_diamond.csv', repo_type='dataset')" >/dev/null 2>&1; then
    TASKS=$TASKS,gpqa_diamond_nothink
  else
    echo "[$LABEL] no access to the gated dataset Idavidrein/gpqa: skipping gpqa_diamond_nothink"
  fi
  lm_eval run --model vllm \
    --model_args "pretrained=$MODEL,dtype=auto,gpu_memory_utilization=0.85,max_model_len=8192,seed=0,enable_thinking=False" \
    --tasks "$TASKS" \
    --gen_kwargs max_gen_toks=2048 "${OUT[@]}" \
    > "logs/lm_eval_${LABEL}_nothink.log" 2>&1
  grep -aE "^\|" "logs/lm_eval_${LABEL}_nothink.log" | grep -avE "^\| *- " || true
fi

if [[ $PART == all || $PART == think ]]; then
  lm_eval run --model vllm \
    --model_args "pretrained=$MODEL,dtype=auto,gpu_memory_utilization=0.90,max_model_len=40960,seed=0,enable_thinking=True,think_end_token=</think>" \
    --tasks aime24_thinking,aime25_thinking "${OUT[@]}" \
    > "logs/lm_eval_${LABEL}_think.log" 2>&1
  grep -aE "^\|" "logs/lm_eval_${LABEL}_think.log" || true
fi
