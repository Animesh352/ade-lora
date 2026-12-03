from adelora.analysis import bootstrap_f1, sentence_counts


def test_sentence_counts_normalizes():
    rec = {"gold": [["Aspirin", "Rash"], ["aspirin", "rash."]], "pred": [["aspirin", "rash"], ["x", "y"]]}
    assert sentence_counts(rec) == (1, 2, 1)


def test_bootstrap_interval_brackets_point_estimate():
    counts = [(1, 1, 1)] * 50 + [(0, 1, 0)] * 20 + [(0, 0, 1)] * 30
    lo, hi = bootstrap_f1(counts, reps=300)
    point = 2 * 50 / (70 + 80)
    assert 0.0 <= lo <= point <= hi <= 1.0
    assert bootstrap_f1([(1, 1, 1)] * 10, reps=50) == (1.0, 1.0)
