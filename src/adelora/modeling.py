"""Model loading and batched generation."""

from __future__ import annotations

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_base(name_or_path: str):
    tok = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(name_or_path, dtype=torch.float32)
    return tok, model


def load_with_adapter(base: str, adapter_dir: str):
    from peft import PeftModel

    tok, model = load_base(base)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    return tok, model


@torch.inference_mode()
def generate(
    model,
    tok,
    prompts: list[str],
    max_source_len: int,
    max_new_tokens: int,
    batch_size: int = 32,
    progress: bool = False,
) -> list[str]:
    """Greedy decoding. Prompts are length-sorted for efficient batching."""
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[str] = [""] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        enc = tok(
            [prompts[i] for i in idx],
            max_length=max_source_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text
        if progress:
            print(f"  generated {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    return out
