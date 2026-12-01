"""Pick the semantic-cache matching rule from data.

eval/cache_pairs.jsonl has question pairs labelled same=true (paraphrases: one answer serves
both) and same=false (near-misses: similar wording, different answer). We measure, for each
matching rule, how many paraphrases would hit (saved LLM calls) and how many near-misses would
hit (false hits = WRONG answers served from cache). A false hit is far worse than a miss.

Rules compared:
  1. embedding cosine >= t                         (classic semantic cache)
  2. cosine >= candidate_t AND same numbers
  3. 2. AND the LLM says one answer serves both     (what the API uses)

eval/cache_pairs_holdout.jsonl was written before rule 3 was tuned - report both.

    python scripts/calibrate_cache.py [--llm] [--report eval/reports/cache-calibration.md]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from enterprise_rag.config import ROOT, settings
from enterprise_rag.generation.cache import LLMEquivalence, numbers_match
from enterprise_rag.generation.llm import OllamaClient
from enterprise_rag.retrieval.models import Models

MARGIN = 0.01


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def rates(hit: np.ndarray, same: np.ndarray) -> str:
    return f"{hit[same].mean():.0%} | {int(hit[~same].sum())}/{int((~same).sum())}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also evaluate the LLM equivalence check")
    ap.add_argument("--candidate", type=float, nargs="*", default=[0.80, 0.85])
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    dense = Models(settings).dense
    verifier = None
    if args.llm:
        verifier = LLMEquivalence(OllamaClient(settings.ollama_url, settings.llm_model, 0.0,
                                               settings.llm_num_ctx, settings.llm_timeout_s))
    out = [f"## Semantic cache calibration\n\nModel: `{settings.dense_model}` (fastembed's query and "
           "passage embeddings are identical for this model, so there is one embedding mode).\n"]
    safe_dev = None
    for name in ("cache_pairs.jsonl", "cache_pairs_holdout.jsonl"):
        pairs = load(ROOT / "eval" / name)
        same = np.array([p["same"] for p in pairs])
        sims = cosine(np.array(list(dense.embed([p["a"] for p in pairs]))),
                      np.array(list(dense.embed([p["b"] for p in pairs]))))
        pos, neg = sims[same], sims[~same]
        out.append(f"### {name}: {same.sum()} paraphrase pairs, {(~same).sum()} near-miss pairs\n")
        out.append(f"- cosine, paraphrases: min {pos.min():.3f} / median {np.median(pos):.3f} / max {pos.max():.3f}")
        out.append(f"- cosine, near-misses: min {neg.min():.3f} / median {np.median(neg):.3f} / max {neg.max():.3f}\n")
        if safe_dev is None:
            safe_dev = round(float(neg.max()) + MARGIN, 3)
            out.append(f"Lowest zero-false-hit cosine threshold on this set (+{MARGIN}): **{safe_dev}**\n")
            out.append("| cosine threshold | paraphrase hits | near-miss (false) hits |\n|---|---|---|")
            for t in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97):
                out.append(f"| {t:.2f} | {rates(sims >= t, same)} |")
            worst = sorted(zip(neg, [p for p in pairs if not p["same"]], strict=True), key=lambda x: -x[0])[:5]
            out.append("\nMost similar near-misses (the dangerous ones):\n")
            out += [f"- {s:.3f}  \"{p['a']}\" vs \"{p['b']}\"" for s, p in worst]
            out.append("")

        nums = np.array([numbers_match(p["a"], p["b"]) for p in pairs])
        llm_ok, lat = np.zeros(len(pairs), bool), []
        if verifier:
            low = min(args.candidate)
            for i, p in enumerate(pairs):
                if sims[i] >= low and nums[i]:   # the API only asks the LLM about real candidates
                    t0 = time.perf_counter()
                    llm_ok[i] = verifier.same_answer(p["a"], p["b"]) is True
                    lat.append((time.perf_counter() - t0) * 1000)
        out.append("| rule | paraphrase hits | near-miss (false) hits |\n|---|---|---|")
        out.append(f"| cosine >= {safe_dev} (dev-safe threshold) | {rates(sims >= safe_dev, same)} |")
        for c in args.candidate:
            out.append(f"| cosine >= {c} + same numbers | {rates((sims >= c) & nums, same)} |")
            if verifier:
                out.append(f"| cosine >= {c} + same numbers + LLM check | {rates((sims >= c) & nums & llm_ok, same)} |")
        if lat:
            out.append(f"\nLLM check latency: p50 {statistics.median(lat):.0f} ms over {len(lat)} calls")
        if verifier:
            fp = [p for i, p in enumerate(pairs) if not p["same"] and sims[i] >= min(args.candidate) and nums[i] and llm_ok[i]]
            out += ["\nFalse hits that got past every check:"] + [f"- \"{p['a']}\" vs \"{p['b']}\"" for p in fp] if fp else []
        out.append("")
    text = "\n".join(out)
    print(text)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
