"""Error analysis for one predictions file, plus a results table across runs.

Usage:
    python -m adelora.analysis --runs results/zero_shot results/few_shot results/qa_pipeline \
        results/lora --focus results/lora --config configs/flan_t5_base_lora.toml \
        --out results/error_analysis.md
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .config import Config
from .data import load_corpus, split_by_document
from .metrics import _overlap, norm


def load_preds(run: Path) -> list[dict]:
    with open(run / "predictions.jsonl") as f:
        return [json.loads(line) for line in f]


def sentence_counts(rec: dict) -> tuple[int, int, int]:
    """(exact true positives, predicted pairs, gold pairs) for one sentence, normalized."""
    gold = {(norm(d), norm(e)) for d, e in rec["gold"]}
    pred = {(norm(d), norm(e)) for d, e in rec["pred"]}
    return len(gold & pred), len(pred), len(gold)


def bootstrap_f1(counts: list[tuple[int, int, int]], reps: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval for exact pair F1, resampling sentences with replacement."""
    rng = random.Random(seed)
    n = len(counts)
    f1s = []
    for _ in range(reps):
        tp = npred = ngold = 0
        for _ in range(n):
            a, b, c = counts[rng.randrange(n)]
            tp, npred, ngold = tp + a, npred + b, ngold + c
        f1s.append(2 * tp / (npred + ngold) if npred + ngold else 0.0)
    f1s.sort()
    return f1s[int(0.025 * reps)], f1s[int(0.975 * reps) - 1]


def classify(rec: dict, sentence: str) -> Counter:
    """Count error types for one sentence (pairs normalized)."""
    c: Counter = Counter()
    gold = {(norm(d), norm(e)) for d, e in rec["gold"]}
    pred = {(norm(d), norm(e)) for d, e in rec["pred"]}
    if not gold and pred:
        c["false_alarm_sentence"] += 1
    if gold and not pred:
        c["missed_sentence"] += 1
    for d, e in pred - gold:
        if not gold:
            c["fp_on_negative_sentence"] += 1
            continue
        same_drug = any(d == gd for gd, _ in gold)
        near = any(_overlap(d, gd) and _overlap(e, ge) for gd, ge in gold)
        if near:
            c["fp_boundary_mismatch"] += 1
        elif same_drug:
            c["fp_wrong_effect_for_right_drug"] += 1
        else:
            c["fp_other"] += 1
        s = sentence.lower()
        if d not in s or e not in s:
            c["fp_not_in_sentence"] += 1
    c["fn_pair"] += len(gold - pred)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--focus", required=True, help="run to analyse in detail")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    splits = split_by_document(load_corpus(cfg.raw_dir), cfg.split_fractions, cfg.split_seed)
    sent = {e.uid: e.sentence for e in splits["test"]}
    train_drugs = {norm(d) for e in splits["train"] for d, _ in e.pairs}

    lines = ["# Results and error analysis", ""]
    lines += [
        "| Run | Exact P | Exact R | Exact F1 (95% CI) | Lenient F1 | Detection F1 | Well-formed "
        "| Unseen-drug R |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in args.runs:
        m = json.loads((Path(r) / "metrics.json").read_text())
        pe, pl, de = m["pairs_exact"], m["pairs_lenient"], m["detection"]
        lo, hi = bootstrap_f1([sentence_counts(rec) for rec in load_preds(Path(r))])
        lines.append(
            f"| {Path(r).name} | {pe['precision']:.3f} | {pe['recall']:.3f} | "
            f"{pe['f1']:.3f} ({lo:.3f} to {hi:.3f}) | "
            f"{pl['f1']:.3f} | {de['f1']:.3f} | {m['well_formed_rate']:.3f} | "
            f"{m['recall_unseen_drug']['recall']:.3f} (n={m['recall_unseen_drug']['n_gold']}) |"
        )

    focus = load_preds(Path(args.focus))
    total: Counter = Counter()
    for rec in focus:
        total += classify(rec, sent[rec["uid"]])

    # recall by number of gold pairs in the sentence
    buckets: dict[str, list[int]] = {"1": [0, 0], "2": [0, 0], "3+": [0, 0]}
    for rec in focus:
        g = {(norm(d), norm(e)) for d, e in rec["gold"]}
        if not g:
            continue
        p = {(norm(d), norm(e)) for d, e in rec["pred"]}
        k = "1" if len(g) == 1 else "2" if len(g) == 2 else "3+"
        buckets[k][0] += len(g & p)
        buckets[k][1] += len(g)

    lines += ["", f"## Error breakdown for `{Path(args.focus).name}` on the test split", ""]
    lines += ["| Error type | Count |", "|---|---|"]
    labels = {
        "false_alarm_sentence": "Negative sentences where the model reported a pair",
        "missed_sentence": "Positive sentences where the model reported nothing",
        "fn_pair": "Gold pairs missed (exact)",
        "fp_on_negative_sentence": "Predicted pairs on negative sentences",
        "fp_boundary_mismatch": "Predicted pairs that overlap a gold pair but differ in span",
        "fp_wrong_effect_for_right_drug": "Right drug, effect not in gold",
        "fp_other": "Other wrong pairs",
        "fp_not_in_sentence": "Predicted pairs with a span not copied from the sentence",
    }
    for k, label in labels.items():
        lines.append(f"| {label} | {total.get(k, 0)} |")
    lines += ["", "Exact recall by number of gold pairs in the sentence:", ""]
    lines += ["| Gold pairs per sentence | Recall | Gold pairs |", "|---|---|---|"]
    for k, (tp, n) in buckets.items():
        lines.append(f"| {k} | {tp / n:.3f} | {n} |" if n else f"| {k} | n/a | 0 |")

    rng = random.Random(0)

    def show(title: str, recs: list[dict]) -> None:
        lines.extend(["", f"### {title}", ""])
        for rec in rng.sample(recs, min(args.examples, len(recs))):
            lines.append(f"- Sentence: {sent[rec['uid']]}")
            lines.append(f"  - Gold: {rec['gold'] or 'none'}")
            lines.append(f"  - Predicted: {rec['pred'] or 'none'}")

    def is_boundary(rec: dict) -> bool:
        g = {(norm(d), norm(e)) for d, e in rec["gold"]}
        p = {(norm(d), norm(e)) for d, e in rec["pred"]}
        return bool(g) and any(any(_overlap(d, gd) and _overlap(e, ge) for gd, ge in g) for d, e in p - g)

    lines += ["", "## Examples (random, seed 0)"]
    show("Boundary mismatches", [r for r in focus if is_boundary(r)])
    show("False alarms on negative sentences", [r for r in focus if not r["gold"] and r["pred"]])
    show("Missed positive sentences", [r for r in focus if r["gold"] and not r["pred"]])
    unseen = [r for r in focus if any(norm(d) not in train_drugs for d, _ in r["gold"])]
    show("Sentences whose drug never appears in training", unseen)

    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
