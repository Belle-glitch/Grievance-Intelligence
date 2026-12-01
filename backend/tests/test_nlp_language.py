"""Exercise language-style rules and the compact character classifier."""

import json

import pytest

from backend.nlp.language import LanguageModel, detect_language, fit_language_model


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("गली में नल से पानी नहीं आ रहा", "hi"),
        ("HP बंद है। संपर्क नंबर [PHONE]", "hi"),
        ("The water pressure has dropped since last week.", "en"),
        ("No water in the Shivpuri lane since Friday.", "en"),
        ("pānī nahi aata, please check karo", "hinglish"),
        ("nal band", "hinglish"),
        ("पानी नहीं आया, please check the tanker", "mixed"),
        ("[PHONE] 1234", "mixed"),
    ],
)
def test_script_and_lexicon_cover_supported_styles(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_character_classifier_uses_fitted_non_dictionary_substrings() -> None:
    training = [
        ("will you schedule another service visit", "en"),
        ("the worker already checked this once", "en"),
        ("schedule inspection sometime today", "en"),
        ("bharwaao rukwaao", "hinglish"),
        ("bharwaao bulwaao", "hinglish"),
        ("dobara bharwaao", "hinglish"),
        ("नल बंद है", "hi"),
    ]
    model = fit_language_model(training)
    restored = LanguageModel.from_dict(json.loads(json.dumps(model.to_dict())))

    assert model.to_dict() == fit_language_model(reversed(training)).to_dict()
    assert restored.to_dict() == model.to_dict()
    assert detect_language("phir bharwao", restored) == "hinglish"
    assert detect_language("schedule another inspection", restored) == "en"
    assert detect_language("bharwaa", restored) == "hinglish"
    assert detect_language("bharwaa") == "en"


def test_character_classifier_skips_redaction_placeholders() -> None:
    training = [("report [EMAIL]", "en"), ("shikayat [EMAIL]", "hinglish")]
    with_tags = fit_language_model(training)
    without_tags = fit_language_model([("report", "en"), ("shikayat", "hinglish")])
    assert with_tags.to_dict() == without_tags.to_dict()


def test_invalid_model_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="both English and Hinglish"):
        fit_language_model([("there is no water", "en")])
    with pytest.raises(ValueError, match="format"):
        LanguageModel.from_dict({"version": 0, "weights": {"^no": 0.1}})
    with pytest.raises(ValueError, match="format"):
        LanguageModel.from_dict([])
    with pytest.raises(ValueError, match="weights"):
        LanguageModel.from_dict({"version": 1, "weights": {"^no": float("nan")}})
