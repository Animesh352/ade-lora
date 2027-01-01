from adelora.fmt import build_prompt, format_target, parse_output


def test_roundtrip():
    pairs = [("5-FU", "severe mucositis"), ("cisplatin", "renal failure")]
    p = parse_output(format_target(pairs))
    assert p.pairs == pairs and p.well_formed


def test_none():
    assert format_target([]) == "none"
    p = parse_output("None.")
    assert p.pairs == [] and p.well_formed


def test_malformed_chunks_are_dropped():
    p = parse_output("drug: aspirin | effect: tinnitus ; lithium")
    assert p.pairs == [("aspirin", "tinnitus")]
    assert not p.well_formed


def test_empty_and_partial():
    assert not parse_output("").well_formed
    assert parse_output("drug: ;").pairs == []
    assert parse_output("drug: x | effect: ").pairs == []


def test_duplicates_removed():
    p = parse_output("drug: a | effect: b ; drug: a | effect: b")
    assert p.pairs == [("a", "b")]


def test_prompt_contains_shots():
    s = build_prompt("Target sentence.", [("Shot sentence.", [("a", "b")])])
    assert "Shot sentence." in s and "drug: a | effect: b" in s
    assert s.endswith("Sentence: Target sentence.\nAnswer:")


def test_parser_tolerates_case_spacing_and_trailing_separator():
    p = parse_output("  Drug:aspirin |Effect:  tinnitus ;  ")
    assert p.pairs == [("aspirin", "tinnitus")]
    assert p.well_formed


def test_effect_can_contain_colons():
    p = parse_output("drug: warfarin | effect: bleeding: gastrointestinal")
    assert p.pairs == [("warfarin", "bleeding: gastrointestinal")]
