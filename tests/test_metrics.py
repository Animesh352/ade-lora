import pytest

from adelora.metrics import evaluate, exact_matches, lenient_matches, norm, prf, recall_on_subset


def test_norm():
    assert norm("  Severe   Mucositis. ") == "severe mucositis"


def test_exact_and_lenient():
    gold = [("5-FU", "severe mucositis")]
    assert exact_matches([("5-fu", "Severe mucositis")], gold) == 1
    assert exact_matches([("5-FU", "mucositis")], gold) == 0
    assert lenient_matches([("5-FU", "mucositis")], gold) == 1
    assert lenient_matches([("aspirin", "mucositis")], gold) == 0


def test_lenient_matches_each_gold_once():
    gold = [("x", "rash")]
    assert lenient_matches([("x", "rash"), ("x", "skin rash")], gold) == 1


def test_prf_zero_safe():
    assert prf(0, 0, 0)["f1"] == 0.0
    r = prf(1, 2, 4)
    assert r["precision"] == 0.5 and r["recall"] == 0.25 and r["f1"] == pytest.approx(1 / 3)


def test_evaluate_end_to_end():
    sents = ["5-FU caused mucositis.", "Nothing here.", "Lithium caused lethargy."]
    gold = [[("5-FU", "mucositis")], [], [("Lithium", "lethargy")]]
    pred = [[("5-FU", "mucositis")], [("aspirin", "rash")], []]
    m = evaluate(sents, pred, gold, [True, True, True])
    assert m["pairs_exact"]["tp"] == 1 and m["pairs_exact"]["n_pred"] == 2 and m["pairs_exact"]["n_gold"] == 2
    assert m["detection"]["tp"] == 1 and m["detection"]["accuracy"] == pytest.approx(1 / 3)
    assert m["grounded_rate"] == 0.5


def test_recall_on_subset():
    gold = [[("a", "x"), ("b", "y")]]
    pred = [[("a", "x")]]
    assert recall_on_subset(pred, gold, lambda p: p[0] == "b")["recall"] == 0.0
    assert recall_on_subset(pred, gold, lambda p: p[0] == "a")["recall"] == 1.0


def test_evaluate_counts_repeated_pairs_once():
    # A model that repeats the same pair (with different casing) should not get extra credit or extra
    # false positives for it.
    sents = ["5-FU caused mucositis."]
    gold = [[("5-FU", "mucositis")]]
    pred = [[("5-FU", "mucositis"), ("5-fu", "Mucositis.")]]
    m = evaluate(sents, pred, gold, [True])
    assert m["pairs_exact"]["n_pred"] == 1
    assert m["pairs_exact"]["precision"] == 1.0


def test_evaluate_no_predictions():
    m = evaluate(["Nothing here."], [[]], [[]], [False])
    assert m["grounded_rate"] is None
    assert m["well_formed_rate"] == 0.0
    assert m["detection"]["accuracy"] == 1.0
