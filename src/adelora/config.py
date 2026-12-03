"""Run configuration, read from a TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Config:
    model: str = "google/flan-t5-base"
    raw_dir: str = "data/raw"
    split_seed: int = 13
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)
    neg_per_pos: float = 1.0
    max_source_len: int = 256
    max_target_len: int = 160
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q", "k", "v", "o", "wi_0", "wi_1", "wo"])
    # optimisation
    epochs: int = 2
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 5e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    seed: int = 13
    checkpoint_every: int = 25
    threads: int = 4
    # validation during training
    val_sentences: int = 400
    max_new_tokens: int = 160
    output_dir: str = "runs/flan-t5-base-lora"

    @classmethod
    def load(cls, path: str | Path, **overrides) -> Config:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        raw.update({k: v for k, v in overrides.items() if v is not None})
        if "split_fractions" in raw:
            raw["split_fractions"] = tuple(raw["split_fractions"])
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)
