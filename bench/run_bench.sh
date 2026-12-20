#!/bin/bash
# Serve one model with fixed vLLM settings and run `vllm bench serve` at each request rate.
#
# Usage: bench/run_bench.sh <model_path_or_repo> <label> ["1 4 8 16 24 32 inf"] [num_prompts_override]
# Output: results/bench/<label>/rate_<r>.json, gpumem_rate_<r>.csv
#         logs/bench_server_<label>.log, logs/bench_client_<label>_rate_<r>.log
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=$1
LABEL=$2
RATES=${3:-"1 4 8 16 24 32 inf"}
NUM_OVERRIDE=${4:-}

PORT=18000
URL=http://127.0.0.1:$PORT
SERVED=qwen3-8b                # same API name for every model
TOKENIZER=Qwen/Qwen3-8B        # client-side tokenizer -> identical random prompts
IN_LEN=1024
OUT_LEN=256
OUT_DIR=results/bench/$LABEL
mkdir -p "$OUT_DIR" logs

# --- fixed server settings (identical for every model) ---
vllm serve "$MODEL" \
  --served-model-name $SERVED \
  --host 127.0.0.1 --port $PORT \
  --kv-cache-dtype auto \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --no-enable-prefix-caching \
  --seed 0 \
  > "logs/bench_server_$LABEL.log" 2>&1 &
SERVER_PID=$!
SAMPLER_PID=
cleanup() {
  [ -n "$SAMPLER_PID" ] && kill "$SAMPLER_PID" 2>/dev/null || true
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[$LABEL] waiting for server (pid $SERVER_PID)..."
for _ in $(seq 1 600); do
  curl -sf "$URL/health" >/dev/null && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died"; tail -30 "logs/bench_server_$LABEL.log"; exit 1; }
  sleep 1
done
curl -sf "$URL/health" >/dev/null || { echo "server not ready after 600 s"; exit 1; }
echo "[$LABEL] server ready"

for R in $RATES; do
  if [ -n "$NUM_OVERRIDE" ]; then
    N=$NUM_OVERRIDE
  elif [ "$R" = "inf" ]; then
    N=1000
  else  # ~120 s of arrivals, clamped to [200, 1000]
    N=$(python3 -c "print(min(1000, max(200, int(float('$R') * 120))))")
  fi

  # sample GPU memory every 100 ms for the duration of this run
  nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 100 \
    > "$OUT_DIR/gpumem_rate_$R.csv" &
  SAMPLER_PID=$!

  echo "[$LABEL] rate=$R num_prompts=$N"
  vllm bench serve \
    --backend openai --base-url "$URL" \
    --model $SERVED --tokenizer $TOKENIZER \
    --dataset-name random \
    --random-input-len $IN_LEN --random-output-len $OUT_LEN \
    --random-range-ratio 0 --ignore-eos --temperature 0 \
    --seed 42 \
    --request-rate "$R" --burstiness 1 \
    --num-prompts "$N" --num-warmups 10 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
    --save-result --result-dir "$OUT_DIR" --result-filename "rate_$R.json" \
    --label "$LABEL" \
    > "logs/bench_client_${LABEL}_rate_$R.log" 2>&1

  kill "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" 2>/dev/null || true; SAMPLER_PID=
  PEAK=$(awk -F', ' 'NR>0 && $2>m {m=$2} END {print m}' "$OUT_DIR/gpumem_rate_$R.csv")
  echo "[$LABEL] rate=$R done, peak GPU memory ${PEAK} MiB"
  grep -aE "Output token throughput|Median TTFT|P99 TTFT|Median TPOT|P99 TPOT|Failed requests" \
    "logs/bench_client_${LABEL}_rate_$R.log" | sed 's/^/    /'
done
