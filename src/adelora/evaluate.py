"""Run a model on a split and score it.

Modes:
  zero-shot   base model, instruction only
  few-shot    base model, instruction plus fixed examples from the training split
  qa-pipeline base model, three plain questions per sentence (does it report an
              ADE? which drug? what effect?). Flan-T5 cannot follow the pair
              format zero-shot, so this is the stronger prompting baseline.
  lora        base model with a trained LoRA adapter (merged for inference)

Usage:
    python -m adelora.evaluate --config configs/flan_t5_base_lora.toml --mode zero-shot \
        --split test --out results/zero_shot
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .config import Config
from .data import Example, load_corpus, split_by_document
from .fmt import build_prompt, format_target, parse_output
from .metrics import evaluate, norm, recall_on_subset
from .modeling import generate, load_base, load_with_adapter


def pick_shots(train: list[Example], k_pos: int = 2, k_neg: int = 1) -> list[Example]:
    """Deterministic few-shot examples: short positives (one with two pairs) and one negative."""
    pos = sorted((e for e in train if e.is_positive), key=lambda e: (len(e.sentence), e.uid))
    neg = sorted((e for e in train if not e.is_positive), key=lambda e: (len(e.sentence), e.uid))
    two = [e for e in pos if len(e.pairs) == 2 and len(e.sentence) > 60][:1]
    one = [e for e in pos if len(e.pairs) == 1 and len(e.sentence) > 60][: k_pos - len(two)]
    negs = [e for e in neg if len(e.sentence) > 60][:k_neg]
    return one + two + negs


QA_DETECT = (
    "Does the following sentence report an adverse effect caused by a drug?\n\n"
    "Sentence: {s}\n\nOptions: yes, no"
)
QA_DRUG = "Which drug caused the adverse effect described in this sentence?\n\nSentence: {s}"
QA_EFFECT = "What adverse effect did {d} cause in this sentence?\n\nSentence: {s}"


def qa_pipeline(model, tok, exs: list[Example], cfg: Config) -> list[str]:
    """Prompting baseline: one pair per sentence at most, written in the pair format."""

    def gen(ps: list[str], n: int) -> list[str]:
        return generate(model, tok, ps, cfg.max_source_len, n, batch_size=32)

    det = gen([QA_DETECT.format(s=e.sentence) for e in exs], 4)
    idx = [i for i, d in enumerate(det) if d.strip().lower().startswith("yes")]
    drugs = gen([QA_DRUG.format(s=exs[i].sentence) for i in idx], 24)
    effects = gen([QA_EFFECT.format(d=d.strip(), s=exs[i].sentence) for i, d in zip(idx, drugs)], 32)
    outs = ["none"] * len(exs)
    for i, d, e in zip(idx, drugs, effects):
        d, e = d.strip(), e.strip()
        outs[i] = format_target([(d, e)]) if d and e else ""
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["zero-shot", "few-shot", "qa-pipeline", "lora"], required=True)
    ap.add_argument("--split", choices=["validation", "test"], default="test")
    ap.add_argument("--model", help="override base model name or local path")
    ap.add_argument("--adapter", help="adapter dir for --mode lora")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = Config.load(args.config, model=args.model)
    torch.set_num_threads(cfg.threads)

    splits = split_by_document(load_corpus(cfg.raw_dir), cfg.split_fractions, cfg.split_seed)
    exs = splits[args.split][: args.limit] if args.limit else splits[args.split]

    shots = None
    if args.mode == "few-shot":
        shots = [(e.sentence, e.pairs) for e in pick_shots(splits["train"])]
    if args.mode == "lora":
        tok, model = load_with_adapter(cfg.model, args.adapter or str(Path(cfg.output_dir) / "adapter"))
    else:
        tok, model = load_base(cfg.model)

    t0 = time.time()
    if args.mode == "qa-pipeline":
        outs = qa_pipeline(model, tok, exs, cfg)
    else:
        prompts = [build_prompt(e.sentence, shots) for e in exs]
        src_len = 512 if shots else cfg.max_source_len
        outs = generate(model, tok, prompts, src_len, cfg.max_new_tokens, batch_size=32, progress=True)
    secs = time.time() - t0
    parsed = [parse_output(o) for o in outs]

    metrics = evaluate(
        [e.sentence for e in exs],
        [p.pairs for p in parsed],
        [e.pairs for e in exs],
        [p.well_formed for p in parsed],
    )
    train_drugs = {norm(d) for e in splits["train"] for d, _ in e.pairs}
    metrics["recall_unseen_drug"] = recall_on_subset(
        [p.pairs for p in parsed], [e.pairs for e in exs], lambda pr: norm(pr[0]) not in train_drugs
    )
    metrics["recall_seen_drug"] = recall_on_subset(
        [p.pairs for p in parsed], [e.pairs for e in exs], lambda pr: norm(pr[0]) in train_drugs
    )
    metrics.update(
        {
            "mode": args.mode,
            "split": args.split,
            "model": cfg.model,
            "seconds": round(secs, 1),
            "sentences_per_s": round(len(exs) / secs, 2),
        }
    )
    if shots:
        metrics["shots"] = [s for s, _ in shots]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out / "predictions.jsonl", "w") as f:
        for e, o, p in zip(exs, outs, parsed):
            f.write(
                json.dumps(
                    {
                        "uid": e.uid,
                        "pmid": e.pmid,
                        "gold": [list(x) for x in e.pairs],
                        "pred": [list(x) for x in p.pairs],
                        "raw": o,
                        "well_formed": p.well_formed,
                    }
                )
                + "\n"
            )
    pe = metrics["pairs_exact"]
    print(
        f"{args.mode} {args.split}: exact P {pe['precision']:.3f} R {pe['recall']:.3f} "
        f"F1 {pe['f1']:.3f} | lenient F1 {metrics['pairs_lenient']['f1']:.3f} | "
        f"detect F1 {metrics['detection']['f1']:.3f} | well-formed {metrics['well_formed_rate']:.3f}"
    )


if __name__ == "__main__":
    main()
