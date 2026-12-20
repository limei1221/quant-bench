"""Scoring helpers for aime24_thinking, aime25_thinking and gpqa_diamond_nothink.

lm-eval's `repeats: N` sends N sampled generations per question, but the stock AIME and
GPQA scorers look only at results[0]. These score every generation and report:
  exact_match - mean over the N samples (avg@N, the usual way to report sampled reasoning)
  pass_at_n   - 1 if any of the N samples is correct
For thinking mode, lm-eval (with think_end_token) passes only the text after the last </think>.
"""
import re

from lm_eval.tasks.aime.utils import process_results as _aime_one
from lm_eval.tasks.gpqa.cot_zeroshot.utils import process_docs as gpqa_process_docs  # noqa: F401


def _flat(results):
    # default filter -> [s]; take_first_k filter -> [[s1, ..., sk]] (one entry per request)
    out = []
    for r in results:
        out.extend(r if isinstance(r, (list, tuple)) else [r])
    return out


def aime_process_results(doc, results):
    results = _flat(results)
    hits = [_aime_one(doc, [r])["exact_match"] for r in results]
    return {"exact_match": sum(hits) / len(hits), "pass_at_n": int(any(hits))}


_GPQA_PATTERNS = [
    r"answer is\s*\(?\s*([ABCD])\s*\)?",      # "The answer is (C)"
    r"answer\s*[:：]\s*\**\s*\(?\s*([ABCD])\b",  # "Answer: C", "**Answer:** (C)"
    r"\\boxed\{\s*\(?([ABCD])\)?\s*\}",       # "\boxed{C}"
    r"\(([ABCD])\)",                          # last "(C)" anywhere
]


def gpqa_extract(text):
    for pat in _GPQA_PATTERNS:
        hits = re.findall(pat, text, flags=re.IGNORECASE)
        if hits:
            return hits[-1].upper()
    return None


def gpqa_process_results(doc, results):
    results = _flat(results)
    target = doc["answer"].strip("() ").upper()  # process_docs stores "(C)"
    hits = [int(gpqa_extract(r) == target) for r in results]
    return {"exact_match": sum(hits) / len(hits), "pass_at_n": int(any(hits))}
