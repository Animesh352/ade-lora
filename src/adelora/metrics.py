"""Pair-level and sentence-level metrics.

* Exact pair F1: a predicted (drug, effect) pair counts only if both strings
  match a gold pair after light normalization (case, whitespace, surrounding
  punctuation). This is the headline number.
* Lenient pair F1: drug and effect each count if they overlap a gold span by
  at least one token. Each gold pair can be matched once. This shows how much of
  the exact-match gap is boundary disagreement ("severe mucositis" vs
  "mucositis") rather than a wrong pair.
* Sentence detection: does the model say the sentence reports any ADE.
* Well-formed rate: share of outputs that follow the answer format.
* Grounded rate: share of predicted pairs whose drug and effect both appear
  verbatim (case-insensitive) in the sentence. Gold spans always do.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable

from .data import Pair

_PUNCT = string.punctuation + " "


def norm(s: str) -> str:
    s = re.sub(r"\s+", " ", s.lower()).strip(_PUNCT)
    return s


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _overlap(a: str, b: str) -> bool:
    return bool(_tokens(a) & _tokens(b))


def prf(tp: int, n_pred: int, n_gold: int) -> dict[str, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


def exact_matches(pred: list[Pair], gold: list[Pair]) -> int:
    g = {(norm(d), norm(e)) for d, e in gold}
    p = {(norm(d), norm(e)) for d, e in pred}
    return len(p & g)


def lenient_matches(pred: list[Pair], gold: list[Pair]) -> int:
    used: set[int] = set()
    tp = 0
    for pd, pe in pred:
        for i, (gd, ge) in enumerate(gold):
            if i not in used and _overlap(pd, gd) and _overlap(pe, ge):
                used.add(i)
                tp += 1
                break
    return tp


def _unique(pairs: list[Pair]) -> list[Pair]:
    seen, out = set(), []
    for d, e in pairs:
        k = (norm(d), norm(e))
        if k not in seen:
            seen.add(k)
            out.append((d, e))
    return out


def evaluate(
    sentences: list[str],
    preds: list[list[Pair]],
    golds: list[list[Pair]],
    well_formed: list[bool],
) -> dict:
    assert len(sentences) == len(preds) == len(golds) == len(well_formed)
    tp_e = tp_l = n_pred = n_gold = 0
    det_tp = det_fp = det_fn = det_tn = 0
    grounded = 0
    for s, p, g in zip(sentences, preds, golds):
        p, g = _unique(p), _unique(g)
        tp_e += exact_matches(p, g)
        tp_l += lenient_matches(p, g)
        n_pred += len(p)
        n_gold += len(g)
        sl = s.lower()
        grounded += sum(1 for d, e in p if d.lower() in sl and e.lower() in sl)
        pp, gp = bool(p), bool(g)
        det_tp += pp and gp
        det_fp += pp and not gp
        det_fn += gp and not pp
        det_tn += (not pp) and (not gp)
    det = prf(det_tp, det_tp + det_fp, det_tp + det_fn)
    det["accuracy"] = (det_tp + det_tn) / len(sentences) if sentences else 0.0
    return {
        "n_sentences": len(sentences),
        "pairs_exact": prf(tp_e, n_pred, n_gold),
        "pairs_lenient": prf(tp_l, n_pred, n_gold),
        "detection": det,
        "well_formed_rate": sum(well_formed) / len(well_formed) if well_formed else 0.0,
        "grounded_rate": grounded / n_pred if n_pred else None,
    }


def recall_on_subset(preds: Iterable[list[Pair]], golds: Iterable[list[Pair]], keep) -> dict:
    """Exact recall restricted to gold pairs where ``keep(pair)`` is true."""
    tp = n = 0
    for p, g in zip(preds, golds):
        pn = {(norm(d), norm(e)) for d, e in p}
        for d, e in _unique(g):
            if keep((d, e)):
                n += 1
                tp += (norm(d), norm(e)) in pn
    return {"recall": tp / n if n else 0.0, "tp": tp, "n_gold": n}
