"""LoRA fine-tuning of a seq2seq model for ADE pair extraction.

Usage:
    python -m adelora.train --config configs/flan_t5_base_lora.toml [--model PATH] [--limit N]

Writes to ``output_dir``: the best adapter (by validation exact-pair F1),
``train_log.jsonl``, ``config.json`` and ``split_stats.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.data import DataLoader

from .config import Config
from .data import Example, load_corpus, sample_negatives, split_by_document
from .fmt import build_prompt, format_target, parse_output
from .metrics import evaluate
from .modeling import generate, load_base


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_stats(splits: dict[str, list[Example]]) -> dict:
    out = {}
    for name, exs in splits.items():
        out[name] = {
            "documents": len({e.pmid for e in exs}),
            "sentences": len(exs),
            "positive_sentences": sum(e.is_positive for e in exs),
            "gold_pairs": sum(len(e.pairs) for e in exs),
        }
    return out


def make_collate(tok, cfg: Config):
    def collate(batch: list[Example]):
        enc = tok(
            [build_prompt(e.sentence) for e in batch],
            max_length=cfg.max_source_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        lab = tok(
            [format_target(e.pairs) for e in batch],
            max_length=cfg.max_target_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).input_ids
        lab[lab == tok.pad_token_id] = -100
        enc["labels"] = lab
        return enc

    return collate


def quick_eval(model, tok, exs: list[Example], cfg: Config) -> dict:
    outs = generate(
        model,
        tok,
        [build_prompt(e.sentence) for e in exs],
        cfg.max_source_len,
        cfg.max_new_tokens,
        batch_size=32,
    )
    parsed = [parse_output(o) for o in outs]
    return evaluate(
        [e.sentence for e in exs],
        [p.pairs for p in parsed],
        [e.pairs for e in exs],
        [p.well_formed for p in parsed],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="override base model name or local path")
    ap.add_argument("--output-dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="cap training examples (smoke tests)")
    args = ap.parse_args()
    cfg = Config.load(args.config, model=args.model, output_dir=args.output_dir, epochs=args.epochs)

    torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    splits = split_by_document(load_corpus(cfg.raw_dir), cfg.split_fractions, cfg.split_seed)
    (out / "split_stats.json").write_text(json.dumps(split_stats(splits), indent=2))
    train = sample_negatives(splits["train"], cfg.neg_per_pos, cfg.seed)
    if args.limit:
        train = train[: args.limit]
    # Fixed validation subset, stratified so positives are well represented.
    rng = random.Random(cfg.seed)
    val_pos = [e for e in splits["validation"] if e.is_positive]
    val_neg = [e for e in splits["validation"] if not e.is_positive]
    n_pos = min(len(val_pos), cfg.val_sentences // 2)
    val = rng.sample(val_pos, n_pos) + rng.sample(val_neg, min(len(val_neg), cfg.val_sentences - n_pos))

    tok, model = load_base(cfg.model)
    lora = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
    )
    model = get_peft_model(model, lora)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params {n_train:,} of {n_all:,} ({100 * n_train / n_all:.2f}%)")

    collate = make_collate(tok, cfg)

    def epoch_loader(epoch: int) -> DataLoader:
        # A fresh, seeded generator per epoch makes the batch order reproducible,
        # which is what lets a resumed run skip exactly the batches already seen.
        return DataLoader(
            train,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(cfg.seed + epoch),
        )

    n_batches = len(epoch_loader(1))
    steps = cfg.epochs * math.ceil(n_batches / cfg.grad_accum)  # optimizer steps
    warm = max(1, int(cfg.warmup_ratio * steps))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_lambda(s: int) -> float:  # linear warmup, then linear decay to zero
        if s < warm:
            return (s + 1) / warm
        return max(0.0, (steps - s) / max(1, steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Resume from the last checkpoint if one exists (CPU runs are long).
    ckpt_path = out / "checkpoint.pt"
    best_f1, step, start_epoch, skip_batches, elapsed0 = -1.0, 0, 1, 0, 0.0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        set_peft_model_state_dict(model, ck["adapter"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"])
        best_f1, step, start_epoch = ck["best_f1"], ck["step"], ck["epoch"]
        skip_batches, elapsed0 = ck["batches_done"], ck["elapsed_s"]
        print(f"resumed at epoch {start_epoch}, batch {skip_batches}, step {step}")

    def save_checkpoint(epoch: int, batches_done: int) -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "adapter": get_peft_model_state_dict(model),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "best_f1": best_f1,
                "step": step,
                "epoch": epoch,
                "batches_done": batches_done,
                "elapsed_s": time.time() - t0 + elapsed0,
            },
            tmp,
        )
        tmp.replace(ckpt_path)

    log = open(out / "train_log.jsonl", "a")  # noqa: SIM115
    t0 = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        window: list[float] = []
        skip = skip_batches if epoch == start_epoch else 0
        if skip < n_batches:
            for i, batch in enumerate(epoch_loader(epoch), 1):
                if i <= skip:
                    continue
                loss = model(**batch).loss
                (loss / cfg.grad_accum).backward()
                window.append(loss.item())
                if i % cfg.grad_accum and i != n_batches:
                    continue
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or i == n_batches:
                    rec = {
                        "step": step,
                        "epoch": epoch,
                        "loss": round(sum(window) / len(window), 4),
                        "lr": sched.get_last_lr()[0],
                        "elapsed_s": round(time.time() - t0 + elapsed0, 1),
                    }
                    window = []
                    print(json.dumps(rec), flush=True)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                if step % cfg.checkpoint_every == 0:
                    save_checkpoint(epoch, i)
            save_checkpoint(epoch, n_batches)
        m = quick_eval(model, tok, val, cfg)
        rec = {
            "epoch": epoch,
            "step": step,
            "val_pairs_exact_f1": m["pairs_exact"]["f1"],
            "val_detection_f1": m["detection"]["f1"],
            "val_well_formed": m["well_formed_rate"],
            "elapsed_s": round(time.time() - t0 + elapsed0, 1),
        }
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if m["pairs_exact"]["f1"] > best_f1:
            best_f1 = m["pairs_exact"]["f1"]
            model.save_pretrained(out / "adapter")
            (out / "best.json").write_text(json.dumps({"epoch": epoch, **rec}, indent=2))
        save_checkpoint(epoch + 1, 0)
    log.close()
    print(f"done in {math.ceil(time.time() - t0 + elapsed0)}s; best val exact F1 {best_f1:.3f}")


if __name__ == "__main__":
    main()
