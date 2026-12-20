"""Score AIME24 (thinking) and GPQA Diamond (non-thinking) the same way for every model,
from lm-eval's logged samples, using each model's first K samples. Also checks that every
model saw identical prompts (incl. GPQA's shuffled choice order) and counts answers with no
extractable result (for AIME, usually reasoning that hit the 32k-token limit before </think>).

Usage: python eval/score_thinking.py [labels...]   (default: every label in README)
Writes results/lm_eval/thinking_scored.json
"""
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tasks"))
from reasoning_utils import gpqa_extract, gpqa_process_results  # noqa: E402
from lm_eval.tasks.aime.utils import last_boxed_only_string  # noqa: E402
from reasoning_utils import aime_process_results  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LABELS = sys.argv[1:] or ["bf16", "w4a16_asym_awq", "w8a8", "fp8_block"]
K = {"aime24_thinking": 1, "gpqa_diamond_nothink": 1}
SCORER = {"aime24_thinking": aime_process_results, "gpqa_diamond_nothink": gpqa_process_results}
HAS_ANSWER = {"aime24_thinking": lambda t: last_boxed_only_string(t) is not None,
              "gpqa_diamond_nothink": lambda t: gpqa_extract(t) is not None}


def find_samples(label, task):
    hits = sorted(os.path.join(d, f)
                  for d, _, fs in os.walk(os.path.join(ROOT, f"results/lm_eval/{label}"))
                  for f in fs if f.startswith(f"samples_{task}_") and f.endswith(".jsonl"))
    return hits[-1] if hits else None


out, prompt_hashes = {}, {}
for task, k in K.items():
    print(f"\n{task}: first {k} sample(s) per question")
    for label in LABELS:
        path = find_samples(label, task)
        if not path:
            print(f"  {label:>6}: no samples yet")
            continue
        rows = sorted((json.loads(l) for l in open(path)), key=lambda r: r["doc_id"])
        resps = [r["resps"][0] for r in rows]
        if min(len(x) for x in resps) < k:
            print(f"  {label:>6}: only {min(len(x) for x in resps)} samples per question, need {k}")
            continue
        per_q = [SCORER[task](r["doc"], x[:k]) for r, x in zip(rows, resps)]
        n = len(per_q)
        avg = sum(p["exact_match"] for p in per_q) / n
        sd = math.sqrt(sum((p["exact_match"] - avg) ** 2 for p in per_q) / (n - 1)) / math.sqrt(n)
        pass_k = sum(p["pass_at_n"] for p in per_q) / n
        no_ans = sum(not HAS_ANSWER[task](t) for x in resps for t in x[:k])
        prompt_hashes.setdefault(task, {})[label] = hashlib.sha256(
            "".join(r["arguments"]["gen_args_0"]["arg_0"] for r in rows).encode()).hexdigest()[:12]
        out.setdefault(task, {})[label] = {"n": n, "k": k, "avg": avg, "stderr": sd,
                                          "pass_at_k": pass_k, "no_answer": no_ans,
                                          "samples_logged": len(resps[0])}
        print(f"  {label:>6}: avg@{k} {avg:.4f} ± {sd:.4f} | pass@{k} {pass_k:.4f} | "
              f"answers with nothing extractable: {no_ans}/{n * k} | samples logged: {len(resps[0])}")

print("\nidentical prompts across models:")
for task, h in prompt_hashes.items():
    print(f"  {task}: {'yes' if len(set(h.values())) == 1 else 'NO'} {h}")

json.dump(out, open(os.path.join(ROOT, "results/lm_eval/thinking_scored.json"), "w"), indent=1)
