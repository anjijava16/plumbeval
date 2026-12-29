"""Every number and figure in the paper that comes from EVOUNA. Seeded; writes results.json."""

import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np

from evouna import SYSTEMS, load
from plumbeval import Cascade, Gate, Layer, Score, evaluate, evaluator
from plumbeval.metrics import contains, normalized_match, token_f1
from plumbeval.stats import mean_interval

R = {}
data = {name: load(name) for name in ("NQ", "TQ")}
cells = {(d, s): list(data[d][s].values()) for d in data for s in SYSTEMS}
everything = [c for cs in cells.values() for c in cs]
R["dataset"] = {
    "answers": len(everything),
    "correct": sum(c["human"] for c in everything),
    "cells": {f"{d}/{s}": [len(cs), float(np.mean([c["human"] for c in cs]))] for (d, s), cs in cells.items()},
}

# --- Experiment 2: what failure handling does to a release gate -----------------------------
# The "judge" is the human label, so every error below is caused by failure handling alone.
rng = np.random.default_rng(2026)
TRIALS, N, MARGIN = 2000, 200, 0.05


def gates(rate_wrong, rate_right):
    """Gate on the error rate (lower is better), set MARGIN below each system's true value."""
    false_pass, bias = Counter(), Counter()
    total = 0
    for cs in cells.values():
        wrong_all = np.array([not c["human"] for c in cs])
        truth = wrong_all.mean()
        limit = truth - MARGIN
        for _ in range(TRIALS):
            wrong = wrong_all[rng.integers(0, len(cs), N)]
            failed = rng.random(N) < np.where(wrong, rate_wrong, rate_right)
            ok = ~failed
            readings = {
                "zero": np.where(failed, 0, wrong).mean(),
                "drop": wrong[ok].mean(),
                "oracle": wrong.mean(),
            }
            for policy, reading in readings.items():
                bias[policy] += reading - wrong.mean()
                false_pass[policy] += reading <= limit
            # Counted: the gate needs the reading AND an error rate within its budget.
            false_pass["counted"] += readings["drop"] <= limit and failed.mean() <= 0.02
            # Worst case: a failure counts against the system.
            false_pass["worst"] += np.where(failed, 1, wrong).mean() <= limit
            total += 1
    return {k: v / total for k, v in false_pass.items()}, {k: v / total for k, v in bias.items()}


RATES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
R["gates"] = {}
for name, ratio in (("random", 1), ("selective", 3)):
    for rate in RATES:
        # "selective": the judge fails three times as often on wrong answers.
        fp, bias = gates(min(rate * ratio, 1), rate)
        R["gates"][f"{name}/{rate}"] = {"false_pass": fp, "bias": bias}

# The price of strictness: how often is a good system, MARGIN better than required, held back?
rng_good = np.random.default_rng(99)
R["blocked_good"] = {}
for name, ratio in (("random", 1), ("selective", 3)):
    for rate in RATES:
        held = Counter()
        for cs in cells.values():
            wrong_all = np.array([not c["human"] for c in cs])
            limit = wrong_all.mean() + MARGIN
            wrong = wrong_all[rng_good.integers(0, len(cs), (TRIALS, N))]
            failed = rng_good.random((TRIALS, N)) < np.where(wrong, min(rate * ratio, 1), rate)
            drop = (wrong & ~failed).sum(1) / (~failed).sum(1)
            held["drop"] += (drop > limit).mean()
            held["counted"] += ((drop > limit) | (failed.mean(1) > 0.02)).mean()
            held["worst"] += ((wrong | failed).mean(1) > limit).mean()
            held["zero"] += ((wrong & ~failed).mean(1) > limit).mean()
        R["blocked_good"][f"{name}/{rate}"] = {k: v / len(cells) for k, v in held.items()}

# The same thing once through the packages themselves, end to end, at a 20% failure rate.
subset = cells[("NQ", "gpt35")][:1000]
fails = set(np.random.default_rng(1).choice(len(subset), 200, replace=False).tolist())


@evaluator(name="wrong", direction="lower", threshold=0.0)
def flaky_judge(human, position):
    if position in fails:
        raise TimeoutError("judge unavailable")
    return not human


cases = [{**c, "position": i} for i, c in enumerate(subset)]
truth = float(np.mean([not c["human"] for c in subset]))
run = evaluate(cases, [flaky_judge], gates=[Gate("wrong", max_mean=truth - 0.05)])
s = run.summaries["wrong"]
zeroed = sum(r.scores[0].value or 0 for r in run.results) / len(run.results)
R["end_to_end"] = {"truth": truth, "limit": truth - 0.05, "scored": s.scored, "errors": s.errors,
                   "mean": s.mean, "zeroed": zeroed, "passed": run.passed,
                   "failures": run.gate_results[0].failures}

# --- Experiment 3: how far can cheap layers be trusted? --------------------------------------


@evaluator(name="human", threshold=1.0)
def human_label(human):
    return human


def wilson(k, n):
    from plumbeval.stats import proportion_interval
    return proportion_interval(k, n)


R["layers"] = {}
layers = {
    "normalized_match": Layer(normalized_match, accept=1.0),
    "token_f1>=0.8": Layer(token_f1, accept=0.8),
    "token_f1>=0.5": Layer(token_f1, accept=0.5),
    "contains": Layer(contains, accept=1.0),
}
for name, layer in layers.items():
    run = evaluate(everything, [Cascade([layer], human_label, name="c")])
    settled = [r for r in run.results if r.scores[0].metadata["decided_by"] != "human"]
    wrong = sum(not r.case.metadata["human"] for r in settled)
    agree = sum(bool(r.scores[0].passed) == r.case.metadata["human"] for r in run.results)
    per = {}
    for key, label in SYSTEMS.items():
        mine = [r for r in settled if f"-{key}-" in r.case.id]
        total = sum(f"-{key}-" in c["id"] for c in everything)
        per[label] = [len(mine) / total, sum(not r.case.metadata["human"] for r in mine) / max(len(mine), 1)]
    R["layers"][name] = {"settled": len(settled), "coverage": len(settled) / len(everything),
                         "false_accepts": wrong, "false_accept_rate": wrong / len(settled),
                         "interval": wilson(wrong, len(settled)), "agreement": agree / len(run.results),
                         "per_system": per}
# Metric alone, as if it were the judge.
R["alone"] = {}
for name, metric in (("normalized_match", normalized_match), ("contains", contains)):
    ok = [metric.evaluate(c).passed for c in everything]
    R["alone"][name] = float(np.mean([a == c["human"] for a, c in zip(ok, everything)]))

# --- Experiment 4: comparing two versions ----------------------------------------------------
rng = np.random.default_rng(7)


def boot(diffs, resamples=2000):
    """numpy version of plumbeval.stats.mean_interval, for speed. One row per trial."""
    t, n = diffs.shape
    low, high = np.empty(t), np.empty(t)
    for i in range(t):
        p = np.array([(diffs[i] == v).mean() for v in (-1, 0, 1)])
        draw = rng.multinomial(n, p, size=resamples)
        means = np.sort((draw[:, 2] - draw[:, 0]) / n)
        low[i], high[i] = means[int(0.025 * resamples)], means[math.ceil(0.975 * resamples) - 1]
    return low, high


pairs = []
for d in data:
    names = list(SYSTEMS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sorted(data[d][a].keys() & data[d][b].keys())
            x = np.array([data[d][a][k]["human"] for k in shared], int)
            y = np.array([data[d][b][k]["human"] for k in shared], int)
            if x.mean() < y.mean():
                x, y = y, x  # x is the better one: a change from x to y is a regression
            pairs.append((d, x, y))
R["pairs"] = [[d, len(x), float(x.mean() - y.mean()), float((x != y).mean())] for d, x, y in pairs]
SIZES = [20, 50, 100, 200, 500, 1000]
R["compare"] = {}
trials = 300
for n in SIZES:
    null, power = Counter(), {}
    count = 0
    for d, x, y in pairs:
        gap = x.mean() - y.mean()
        idx = np.array([rng.choice(len(x), n, replace=False) for _ in range(trials)])
        diff = (y - x)[idx]
        # No real change: swap the two answers of each question at random.
        flat = diff * rng.choice([-1, 1], size=diff.shape)
        for name, sample in (("null", flat), ("real", diff)):
            low, high = boot(sample)
            means = sample.mean(axis=1)
            u = x[idx]
            v = u + sample if name == "real" else None
            hits = {"drop": (means < 0).mean(), "drop2": (means <= -0.02).mean(), "paired": (high < 0).mean()}
            if name == "null":
                for k, h in hits.items():
                    null[k] += h
                count += 1
            else:
                bucket = "small" if gap < 0.03 else "medium" if gap < 0.08 else "large"
                power.setdefault(bucket, []).append(hits)
    R["compare"][n] = {
        "false_alarm": {k: v / count for k, v in null.items()},
        "detected": {b: {k: float(np.mean([h[k] for h in hs])) for k in hs[0]} for b, hs in power.items()},
        "pairs": {b: len(hs) for b, hs in power.items()},
    }
# The fast interval must give the package's verdicts.
same = 0
for _ in range(200):
    d, x, y = pairs[rng.integers(len(pairs))]
    sample = (y - x)[rng.choice(len(x), 200, replace=False)]
    low, high = boot(sample[None, :])
    ref = mean_interval([float(v) for v in sample])
    same += (high[0] < 0) == (ref[1] < 0) and (low[0] > 0) == (ref[0] > 0)
R["interval_check"] = same / 200

# --- Experiment 5: the prototype's metrics against reference implementations -----------------
import jiwer
import sacrebleu
from rapidfuzz.distance import JaroWinkler
from rouge_score import rouge_scorer

from plumbeval import metrics as new

sys.path.insert(0, os.environ["LEGACY"])
from custom.evals import metrics as old

rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"])
bleu_ref = sacrebleu.BLEU(tokenize="none", effective_order=True, force=True)
# Lower-case ASCII words only, so that tokenisation cannot explain a difference.
clean = lambda t: " ".join(re.findall(r"[a-z0-9]+", t.lower()))
texts = []
for c in everything:
    a, b = clean(c["output"]), clean(c["expected"][0])
    if a and b:
        texts.append((a, b))
texts = [texts[i] for i in np.random.default_rng(3).choice(len(texts), 5000, replace=False)]
checks = {
    "WER": (lambda a, b: jiwer.wer(b, a), new.word_error_rate, old.word_error_rate),
    "CER": (lambda a, b: jiwer.cer(b, a), new.character_error_rate, old.character_error_rate),
    "BLEU": (lambda a, b: bleu_ref.sentence_score(a, [b]).score / 100, new.bleu, old.bleu_score),
    "ROUGE-1": (lambda a, b: rouge.score(b, a)["rouge1"].fmeasure, new.rouge_n, old.rouge_n),
    "ROUGE-L": (lambda a, b: rouge.score(b, a)["rougeL"].fmeasure, new.rouge_l, old.rouge_l),
    "Jaro-Winkler": (lambda a, b: JaroWinkler.similarity(a, b), new.jaro_winkler, old.jaro_winkler_similarity),
    "Cosine": (None, new.cosine_similarity, old.cosine_similarity_tfidf),
}
R["metrics"] = {"pairs": len(texts)}
for name, (ref, new_metric, old_metric) in checks.items():
    before, after, gaps = 0, 0, []
    for a, b in texts:
        case = {"output": a, "expected": b}
        if ref is None:
            wa, wb = Counter(a.split()), Counter(b.split())
            want = sum(wa[w] * wb[w] for w in wa) / math.sqrt(sum(v * v for v in wa.values()) * sum(v * v for v in wb.values()))
        else:
            want = ref(a, b)
        score = old_metric(dict(case))
        # The prototype inverted its error rates; compare the raw rate it kept in metadata.
        got = score.metadata.get("raw_wer", score.metadata.get("raw_cer", score.score))
        before += abs(got - want) > 1e-6
        gaps.append(abs(got - want))
        after += abs(new_metric.evaluate(case).value - want) > 1e-6
    R["metrics"][name] = {"old_wrong": before / len(texts), "old_gap": float(np.mean(gaps)), "new_wrong": after / len(texts)}

json.dump(R, open("results.json", "w"), indent=1, default=float)
