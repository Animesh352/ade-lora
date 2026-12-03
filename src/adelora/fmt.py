"""Prompt and target formats, and a parser for model output.

T5's SentencePiece vocabulary has no tokens for curly braces, so the target is
a plain line format rather than JSON::

    drug: azithromycin | effect: ototoxicity ; drug: 5-FU | effect: mucositis

and the literal word ``none`` when the sentence reports no adverse drug effect.
``parse_output`` turns any model output back into a list of pairs and says
whether the text followed the format.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Pair

NONE_TOKEN = "none"
PAIR_SEP = " ; "

INSTRUCTION = (
    "Extract every drug and the adverse effect it caused from the sentence below. "
    "Answer as 'drug: <drug> | effect: <effect>' and separate multiple pairs with ' ; '. "
    "If the sentence does not report an adverse drug effect, answer 'none'."
)


def build_prompt(sentence: str, shots: list[tuple[str, list[Pair]]] | None = None) -> str:
    parts = [INSTRUCTION]
    for s, prs in shots or []:
        parts.append(f"Sentence: {s}\nAnswer: {format_target(prs)}")
    parts.append(f"Sentence: {sentence}\nAnswer:")
    return "\n\n".join(parts)


def format_target(pairs: list[Pair]) -> str:
    if not pairs:
        return NONE_TOKEN
    return PAIR_SEP.join(f"drug: {d} | effect: {e}" for d, e in pairs)


_PAIR_RE = re.compile(r"drug\s*:\s*(.+?)\s*\|\s*effect\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)


@dataclass
class Parsed:
    pairs: list[Pair]
    well_formed: bool


def parse_output(text: str) -> Parsed:
    """Parse model output. Chunks that do not match the format are dropped."""
    text = text.strip()
    if text.lower().rstrip(".") == NONE_TOKEN:
        return Parsed([], True)
    if not text:
        return Parsed([], False)
    pairs: list[Pair] = []
    ok = True
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = _PAIR_RE.fullmatch(chunk)
        if not m:
            ok = False
            continue
        drug, effect = m.group(1).strip(), m.group(2).strip()
        if drug and effect and (drug, effect) not in pairs:
            pairs.append((drug, effect))
        elif not (drug and effect):
            ok = False
    return Parsed(pairs, ok and bool(pairs))
