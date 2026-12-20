"""Perplexity on WikiText-2 with vLLM.

Usage: python vllm_eval.py <model_path_or_repo> <wikitext_txt> <out_json>
"""
import json
import math
import sys
import time

from vllm import LLM, SamplingParams

model, text_file, out_file = sys.argv[1:4]
CHUNK, MAX_CHUNKS = 2048, 80

llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
tok = llm.get_tokenizer()

# ---- perplexity: identical 2048-token windows for every model ----
ids = tok(open(text_file).read(), add_special_tokens=False)["input_ids"]
chunks = [ids[i:i + CHUNK] for i in range(0, len(ids) - CHUNK + 1, CHUNK)][:MAX_CHUNKS]
t = time.perf_counter()
outs = llm.generate([{"prompt_token_ids": c} for c in chunks],
                    SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0))
nll, count = 0.0, 0
for c, o in zip(chunks, outs):
    for pos, lp in enumerate(o.prompt_logprobs[1:], start=1):
        nll -= lp[c[pos]].logprob
        count += 1
ppl = math.exp(nll / count)
print(f"\nWikiText-2 perplexity: {ppl:.3f} over {count:,} tokens ({time.perf_counter()-t:.0f}s)")

json.dump({"model": model, "ppl": ppl, "tokens": count}, open(out_file, "w"), indent=1)
