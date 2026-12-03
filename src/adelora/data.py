"""Load ADE-Corpus-V2 and build a document-disjoint split.

The corpus ships as two files:

* ``DRUG-AE.rel``: one pipe-separated row per (drug, adverse effect) relation,
  with the PubMed ID and the sentence it came from.
* ``ADE-NEG.txt``: sentences from the same abstracts that report no adverse
  drug effect, one per line as ``PMID NEG sentence``.

Sentences are grouped so that each example is one sentence with all of its
gold pairs (possibly none). The split is made by PubMed ID, so no abstract
contributes sentences to more than one split. This matters: sentences from the
same case report share drugs and phrasing, and a sentence-level random split
would leak them into the test set.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

Pair = tuple[str, str]  # (drug, effect)


@dataclass
class Example:
    uid: str
    pmid: str
    sentence: str
    pairs: list[Pair] = field(default_factory=list)

    @property
    def is_positive(self) -> bool:
        return bool(self.pairs)

    def to_dict(self) -> dict:
        return {
            "uid": self.uid,
            "pmid": self.pmid,
            "sentence": self.sentence,
            "pairs": [list(p) for p in self.pairs],
        }

    @classmethod
    def from_dict(cls, d: dict) -> Example:
        return cls(d["uid"], d["pmid"], d["sentence"], [tuple(p) for p in d["pairs"]])


def _uid(pmid: str, sentence: str) -> str:
    return hashlib.sha1(f"{pmid}|{sentence}".encode()).hexdigest()[:12]


def load_corpus(raw_dir: str | Path) -> list[Example]:
    """Read the two corpus files and return one Example per unique sentence."""
    raw_dir = Path(raw_dir)
    pairs: dict[tuple[str, str], list[Pair]] = defaultdict(list)
    with open(raw_dir / "DRUG-AE.rel", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            cols = line.split("|")
            if len(cols) != 8:
                raise ValueError(f"expected 8 columns, got {len(cols)}: {line[:80]}")
            pmid, sentence, effect, drug = cols[0], cols[1], cols[2], cols[5]
            pair = (drug, effect)
            if pair not in pairs[(pmid, sentence)]:
                pairs[(pmid, sentence)].append(pair)

    negatives: set[tuple[str, str]] = set()
    with open(raw_dir / "ADE-NEG.txt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            pmid, tag, sentence = line.split(" ", 2)
            if tag != "NEG":
                raise ValueError(f"unexpected tag {tag!r}")
            negatives.add((pmid, sentence))

    examples = [Example(_uid(p, s), p, s, prs) for (p, s), prs in pairs.items()]
    examples += [Example(_uid(p, s), p, s, []) for (p, s) in sorted(negatives) if (p, s) not in pairs]
    examples.sort(key=lambda e: e.uid)
    return examples


def split_by_document(
    examples: list[Example],
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 13,
) -> dict[str, list[Example]]:
    """Assign whole PubMed abstracts to train, validation and test."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    pmids = sorted({e.pmid for e in examples})
    random.Random(seed).shuffle(pmids)
    n = len(pmids)
    n_train = round(fractions[0] * n)
    n_val = round(fractions[1] * n)
    assign = {}
    for i, p in enumerate(pmids):
        assign[p] = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
    out: dict[str, list[Example]] = {"train": [], "validation": [], "test": []}
    for e in examples:
        out[assign[e.pmid]].append(e)
    return out


def sample_negatives(examples: list[Example], neg_per_pos: float, seed: int = 13) -> list[Example]:
    """Keep every positive and a seeded sample of negatives (training only)."""
    pos = [e for e in examples if e.is_positive]
    neg = [e for e in examples if not e.is_positive]
    k = min(len(neg), round(neg_per_pos * len(pos)))
    rng = random.Random(seed)
    kept = pos + rng.sample(neg, k)
    rng.shuffle(kept)
    return kept
