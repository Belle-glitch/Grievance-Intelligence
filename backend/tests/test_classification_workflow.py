"""Check how the fitted model and its scores reach Phase 3 consumers."""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.eval.classification_data import Example
from backend.eval.classification_metrics import score_predictions
from backend.nlp import prediction
from backend.nlp.classifier import fit_classifier, save_classifier
from backend.nlp.hygiene import prepare_text


def test_scores_account_for_an_abstention_and_class_support() -> None:
    rows = [
        Example(str(index), "", "", label, style, "test")
        for index, (label, style) in enumerate((("A", "en"), ("B", "hi"), ("B", "hi")))
    ]
    scores = score_predictions(
        rows,
        np.asarray([[0.95, 0.05], [0.10, 0.90], [0.55, 0.45]]),
        ("A", "B"),
        ["A", "A", "B"],
        0.65,
    )
    assert scores["overall"]["coverage"] == pytest.approx(2 / 3)
    assert scores["overall"]["precision_at_coverage"] == 1
    assert scores["by_style"]["hi"]["abstention_rate"] == 0.5
    assert scores["confusion_matrix"]["counts"] == [[1, 0], [1, 1]]
    assert scores["top_error_modes"] == [{"expected": "B", "predicted": "A", "count": 1}]


def test_prediction_uses_fallback_after_a_local_encoder_becomes_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples = [
        prepare_text(text).phonetic_key
        for text in (
            "handpump lever broken",
            "handpump lever stuck",
            "tanker missed delivery",
            "tanker schedule missed",
        )
    ]
    labels = ["pump", "pump", "tanker", "tanker"]
    model = fit_classifier(
        examples,
        labels,
        examples,
        labels,
        prototype_keys={"pump": examples[:2], "tanker": examples[2:]},
        seed=181,
        label_noise=0,
        threshold=0.1,
    )
    save_classifier(model, tmp_path / prediction.FALLBACK_FILE)
    save_classifier(model, tmp_path / prediction.hybrid_filename("minilm"))
    (tmp_path / prediction.SELECTION_FILE).write_text(
        json.dumps({"embedding": "minilm"}), encoding="utf-8"
    )

    def unavailable(*args, **kwargs):
        raise prediction.EmbeddingUnavailable("Weights are absent")

    monkeypatch.setattr(prediction, "encode_texts", unavailable)
    predicted = prediction.predict_taxonomy(prepare_text("handpump lever broken"), tmp_path)
    assert predicted is not None and predicted.label == "pump"
    assert prediction.predict_taxonomy(prepare_text("0000002345"), tmp_path) is None
