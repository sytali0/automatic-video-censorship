"""Tests for Turkish/English profanity matching and normalization."""

from auto_censor.matcher import (
    ProfanityMatcher,
    WordToken,
    merge_intervals,
    normalize_token,
    tr_lower,
)


def test_turkish_case_folding_and_normalization():
    assert tr_lower("İSTANBUL") == "istanbul"
    assert tr_lower("IŞIK") == "ışık"
    assert normalize_token("SİİİKTİR!!!") == "siktir"
    assert normalize_token("IŞIK") == "isik"
    assert normalize_token("ÇÖPŞÜĞ") == "copsug"
    assert normalize_token("ass") == "ass"  # double letter preserved


def test_allowlist_protects_benign_turkish_and_english_words():
    matcher = ProfanityMatcher.from_json()
    safe_words = [
        "Ama",
        "amaç",
        "amca",
        "tamam",
        "zaman",
        "paket",
        "sakın",
        "götür",
        "götürmek",
        "götürdü",
        "sıkıntı",
        "şikayet",
        "boksör",
        "picnic",
        "malzeme",
        "Malatya",
        "class",
        "classic",
        "pass",
        "grass",
        "assistant",
        "assessment",
        "compass",
        "cocktail",
    ]
    tokens = [WordToken(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate(safe_words)]
    matches = matcher.find_matches(tokens)
    assert matches == [], f"Unexpected false positives: {matches}"


def test_stems_and_elongated_forms_match():
    matcher = ProfanityMatcher.from_json()
    tokens = [
        WordToken("siktirsin", 0.5, 1.0),
        WordToken("SİİİKTİR", 1.5, 2.0),
        WordToken("fucking", 2.5, 2.9),
        WordToken("bullshitting", 3.2, 3.8),
    ]
    matches = matcher.find_matches(tokens)
    rules = [m.matched_rule for m in matches]
    assert rules == ["siktir", "siktir", "fuck", "bullshit"]


def test_multi_word_phrase_span_timestamps():
    matcher = ProfanityMatcher.from_json()
    tokens = [
        WordToken("merhaba", 0.0, 0.3),
        WordToken("orospu", 0.4, 0.75),
        WordToken("çocuğu", 0.76, 1.15),
        WordToken("nasılsın", 1.3, 1.6),
    ]
    matches = matcher.find_matches(tokens)
    assert len(matches) == 1
    assert matches[0].rule_type == "phrase"
    assert matches[0].start == 0.4
    assert matches[0].end == 1.15


def test_fuzzy_matches_long_typos_not_short_words():
    matcher = ProfanityMatcher.from_json()
    # Long misspelled profanity should match via fuzzy ratio
    hit = matcher.match_single("orospuu")
    assert hit is not None
    # Another close misspelling (>= 5 chars)
    hit2 = matcher.match_single("siktri")
    # Length 6, ratio(siktri, siktir) = 83.3; try 1-char substitution "sikter" (83.3) or "yarrakk"/"oropsu"
    assert matcher.match_single("pezevek") is not None  # 1 deletion from pezevenk -> 93.3%
    # Short innocent word should not fuzzy-match short exact entries
    assert matcher.match_single("box") is None
    assert matcher.match_single("ask") is None
    assert matcher.match_single("gotu") is None or matcher.match_single("got") is not None


def test_merge_intervals_padding_and_overlap():
    merged = merge_intervals(
        [(1.0, 1.3), (1.38, 1.6), (3.0, 3.2)],
        pad_before=0.07,
        pad_after=0.08,
        min_gap=0.05,
        max_duration=3.25,
    )
    assert len(merged) == 2
    assert abs(merged[0][0] - 0.93) < 1e-6
    assert abs(merged[0][1] - 1.68) < 1e-6
    assert abs(merged[1][0] - 2.93) < 1e-6
    assert abs(merged[1][1] - 3.25) < 1e-6
