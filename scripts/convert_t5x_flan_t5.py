"""Rebuild a Hugging Face Flan-T5 checkpoint from Google's original T5X release.

Normal use does not need this: pass ``--model google/flan-t5-base`` and the
weights come from the Hugging Face Hub. This script exists because the machine
these results were produced on could not reach the Hub, while Google's public
bucket (gs://t5-data/pretrained_models/t5x/) was reachable. It downloads the
``target.*`` parameter arrays (zarr v2, gzip chunks), maps them to the
``T5ForConditionalGeneration`` layout, and saves model, config and tokenizer.

Usage: python scripts/convert_t5x_flan_t5.py --size base --out models/flan-t5-base
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import T5Config, T5ForConditionalGeneration, T5TokenizerFast

BUCKET = "https://storage.googleapis.com/t5-data"
CHECKPOINTS = {
    "small": "pretrained_models/t5x/flan_t5_small/checkpoint_1198000",
    "base": "pretrained_models/t5x/flan_t5_base/checkpoint_1184000",
}
# Architecture of google/flan-t5-{small,base} (T5 v1.1 layout, gated-GELU).
CONFIGS = {
    "small": dict(d_model=512, d_ff=1024, num_layers=8, num_decoder_layers=8, num_heads=6, d_kv=64),
    "base": dict(d_model=768, d_ff=2048, num_layers=12, num_decoder_layers=12, num_heads=12, d_kv=64),
}
VOCAB = "vocabs/cc_all.32000.100extra/sentencepiece.model"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def load_array(ckpt: str, name: str) -> np.ndarray:
    base = f"{BUCKET}/{ckpt}/target.{name}"
    meta = json.loads(_get(f"{base}/.zarray"))
    shape, chunks = meta["shape"], meta["chunks"]
    assert meta["compressor"]["id"] == "gzip" and meta["order"] == "C", meta
    sep = meta.get("dimension_separator", ".")
    out = np.empty(shape, dtype=np.dtype(meta["dtype"]))
    grid = [range(0, s, c) for s, c in zip(shape, chunks)]
    idx = np.stack(np.meshgrid(*[np.arange(len(g)) for g in grid], indexing="ij"), -1).reshape(-1, len(shape))
    for ix in idx:
        key = sep.join(str(i) for i in ix)
        buf = np.frombuffer(gzip.decompress(_get(f"{base}/{key}")), dtype=out.dtype)
        block = buf.reshape(chunks)
        sl = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(ix, chunks, shape))
        out[sl] = block[tuple(slice(0, x.stop - x.start) for x in sl)]
    return out


def name_map(n_enc: int, n_dec: int) -> dict[str, tuple[str, bool]]:
    """T5X name -> (HF name, transpose?)."""
    m: dict[str, tuple[str, bool]] = {
        "token_embedder.embedding": ("shared.weight", False),
        "encoder.encoder_norm.scale": ("encoder.final_layer_norm.weight", False),
        "encoder.relpos_bias.rel_embedding": (
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            True,
        ),
        "decoder.decoder_norm.scale": ("decoder.final_layer_norm.weight", False),
        "decoder.relpos_bias.rel_embedding": (
            "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            True,
        ),
        "decoder.logits_dense.kernel": ("lm_head.weight", True),
    }
    proj = {"query": "q", "key": "k", "value": "v", "out": "o"}
    for i in range(n_enc):
        t, h = f"encoder.layers_{i}", f"encoder.block.{i}.layer"
        for a, b in proj.items():
            m[f"{t}.attention.{a}.kernel"] = (f"{h}.0.SelfAttention.{b}.weight", True)
        m[f"{t}.pre_attention_layer_norm.scale"] = (f"{h}.0.layer_norm.weight", False)
        for w in ("wi_0", "wi_1", "wo"):
            m[f"{t}.mlp.{w}.kernel"] = (f"{h}.1.DenseReluDense.{w}.weight", True)
        m[f"{t}.pre_mlp_layer_norm.scale"] = (f"{h}.1.layer_norm.weight", False)
    for i in range(n_dec):
        t, h = f"decoder.layers_{i}", f"decoder.block.{i}.layer"
        for a, b in proj.items():
            m[f"{t}.self_attention.{a}.kernel"] = (f"{h}.0.SelfAttention.{b}.weight", True)
            m[f"{t}.encoder_decoder_attention.{a}.kernel"] = (f"{h}.1.EncDecAttention.{b}.weight", True)
        m[f"{t}.pre_self_attention_layer_norm.scale"] = (f"{h}.0.layer_norm.weight", False)
        m[f"{t}.pre_cross_attention_layer_norm.scale"] = (f"{h}.1.layer_norm.weight", False)
        for w in ("wi_0", "wi_1", "wo"):
            m[f"{t}.mlp.{w}.kernel"] = (f"{h}.2.DenseReluDense.{w}.weight", True)
        m[f"{t}.pre_mlp_layer_norm.scale"] = (f"{h}.2.layer_norm.weight", False)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=sorted(CHECKPOINTS), default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = T5Config(
        vocab_size=32128,
        feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=128,
        dropout_rate=0.1,
        layer_norm_epsilon=1e-6,
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
        **CONFIGS[args.size],
    )
    model = T5ForConditionalGeneration(cfg)
    mapping = name_map(cfg.num_layers, cfg.num_decoder_layers)
    ckpt = CHECKPOINTS[args.size]

    with cf.ThreadPoolExecutor(args.workers) as ex:
        arrays = dict(zip(mapping, ex.map(lambda n: load_array(ckpt, n), mapping)))

    state = {}
    for t5x_name, (hf_name, transpose) in mapping.items():
        a = arrays[t5x_name]
        state[hf_name] = torch.from_numpy(np.ascontiguousarray(a.T if transpose else a))
    # T5X stores the vocab padded to 32128 already; HF expects the same.
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    assert set(missing) <= allowed_missing, missing
    assert not unexpected, unexpected

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    # This SentencePiece model already contains the 100 <extra_id_*> pieces
    # (ids 32000-32099), so no extra ids are added on top.
    (out / "spiece.model").write_bytes(_get(f"{BUCKET}/{VOCAB}"))
    tok = T5TokenizerFast.from_pretrained(out, extra_ids=0)
    assert len(tok) == 32100, len(tok)
    tok.save_pretrained(out)
    print(f"saved {args.size} to {out}")


if __name__ == "__main__":
    main()
