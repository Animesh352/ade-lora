from pathlib import Path

from adelora.data import Example, load_corpus, sample_negatives, split_by_document

FIX = Path(__file__).parent / "fixtures"


def test_load_groups_pairs_and_dedupes():
    exs = load_corpus(FIX)
    by_sent = {e.sentence: e for e in exs}
    sent = "We describe the side effects of 5-FU in a patient who suffered severe mucositis and dermatitis."
    multi = by_sent[sent]
    assert multi.pairs == [("5-FU", "severe mucositis"), ("5-FU", "dermatitis")]
    assert len([e for e in exs if e.is_positive]) == 4
    assert len([e for e in exs if not e.is_positive]) == 6


def test_split_is_document_disjoint_and_deterministic():
    exs = load_corpus(FIX)
    a = split_by_document(exs, (0.6, 0.2, 0.2), seed=1)
    b = split_by_document(exs, (0.6, 0.2, 0.2), seed=1)
    docs = [{e.pmid for e in a[k]} for k in ("train", "validation", "test")]
    assert not (docs[0] & docs[1]) and not (docs[0] & docs[2]) and not (docs[1] & docs[2])
    assert sum(len(v) for v in a.values()) == len(exs)
    assert {k: [e.uid for e in v] for k, v in a.items()} == {k: [e.uid for e in v] for k, v in b.items()}


def test_sample_negatives_keeps_all_positives():
    exs = load_corpus(FIX)
    kept = sample_negatives(exs, neg_per_pos=0.5, seed=0)
    assert sum(e.is_positive for e in kept) == 4
    assert sum(not e.is_positive for e in kept) == 2


def test_example_roundtrip():
    e = Example("u", "1", "s", [("a", "b")])
    assert Example.from_dict(e.to_dict()) == e
