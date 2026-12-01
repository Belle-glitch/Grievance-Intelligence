"""Check script preservation, lexicon matching, and cross-script phonetics."""

import pytest

from backend.nlp.normalize import (
    canonical_concepts,
    load_lexicon,
    normalize_text,
    normalize_unicode,
    phonetic_key,
)


def test_unicode_cleanup_preserves_punctuation_and_layout() -> None:
    raw = "\ufeffCafe\u0301\u200d\tपानी ०१२३४५६७८९।\nWHO?"
    assert normalize_unicode(raw) == "Café\tपानी 0123456789।\nWHO?"


def test_normalization_is_idempotent_and_keeps_redaction_tags() -> None:
    raw = "  ‘PAAANIIII’\u200c  —  GOOD पानीीी  १२ बजे !!!  [PERSON]\n[ID_NUMBER]  "
    expected = "'pani' - good पानी 12 बजे! [PERSON] [ID_NUMBER]"
    assert normalize_text(raw) == expected
    assert normalize_text(expected) == expected
    assert normalize_text("Glass was full. Tap still works?") == "Glass was full. Tap still works?"


def test_lexicon_matches_multilingual_phrases_and_whole_words() -> None:
    assert canonical_concepts(
        "नल, HAND-PUMP, pipeline; पानी में बदबू है। पानी की बारी। गली की बत्ती झिलमिल।"
    ) == (
        "handpump",
        "pipeline",
        "smelly_water",
        "supply_timing",
        "street_lighting",
        "flicker",
    )
    assert canonical_concepts("billing issue, no pipe burst") == ("bill", "burst_pipe")
    assert canonical_concepts("pipelineoperator and billingcycle") == ()
    assert load_lexicon().romanized_markers["kharap"] > load_lexicon().romanized_markers["band"]


@pytest.mark.parametrize("text", ["kharab", "kharaab", "kharap", "खराब", "ख़राब"])
def test_phonetic_spelling_equivalences(text: str) -> None:
    assert phonetic_key(text) == "khrb"


def test_phonetics_transliterates_new_words_and_keeps_digits_and_tags() -> None:
    assert phonetic_key("नलकूप १२ [PHONE] [ADDRESS_NO]") == "nlkp 12 [PHONE] [ADDRESS_NO]"
    assert phonetic_key("nalkoop 12 [PHONE] [ADDRESS_NO]") == "nlkp 12 [PHONE] [ADDRESS_NO]"
    assert phonetic_key("  \u200b!!! ") == ""
