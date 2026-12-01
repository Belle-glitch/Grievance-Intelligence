"""Exercise fitted taxonomy heads and the versioned local model artifact."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import softmax

from backend.nlp.classifier import REPRESENTATIONS, fit_classifier, load_classifier, save_classifier

PUMP = "public_health_engineering/handpump/no_water"
TANKER = "public_health_engineering/tanker/late_delivery"
LIGHT = "municipal_services/street_lighting/flickering"
EXAMPLES = {
    PUMP: ("hndpmp dry wtr", "hndpmp pny bnd", "hndpmp nl dry"),
    TANKER: ("tnkr lt dlvry", "tnkr lt hrs", "tnkr vd lt"),
    LIGHT: ("strtlght flckr nght", "strtlght flckr blnk", "strtlght lt flckr"),
}
TRAIN_KEYS = [key for variants in EXAMPLES.values() for key in variants]
TRAIN_LABELS = [label for label, variants in EXAMPLES.items() for _ in variants]
DEV_KEYS = ["hndpmp dry qzxqz", "tnkr lt hrs", "strtlght flckr nght"]
DEV_LABELS = list(EXAMPLES)


def _fitted(representation="char-ngram", *, label_noise=0):
    vocabulary = {label: vector for label, vector in zip(EXAMPLES, np.eye(3), strict=True)}
    embeddings = {}
    if representation != "char-ngram":
        embeddings = {
            "train_embeddings": np.array([vocabulary[label] for label in TRAIN_LABELS]),
            "dev_embeddings": np.array([vocabulary[label] for label in DEV_LABELS]),
            "prototype_embeddings": {
                label: np.tile(vocabulary[label], (len(keys), 1))
                for label, keys in EXAMPLES.items()
            },
        }
    return fit_classifier(
        TRAIN_KEYS,
        TRAIN_LABELS,
        DEV_KEYS,
        DEV_LABELS,
        prototype_keys=EXAMPLES,
        seed=181,
        representation=representation,
        label_noise=label_noise,
        **embeddings,
    )


@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_classification_uses_the_selected_representation(representation):
    model = _fitted(representation)
    embeddings = None if representation == "char-ngram" else np.eye(3)
    predictions = model.predict(DEV_KEYS, embeddings)

    assert model.classes == tuple(sorted(EXAMPLES))
    assert [prediction.label for prediction in predictions] == DEV_LABELS
    assert all(not prediction.needs_review for prediction in predictions)
    assert model.baseline_predict(DEV_KEYS, embeddings) == DEV_LABELS
    probabilities = model.predict_proba(DEV_KEYS, embeddings)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        [prediction.confidence for prediction in predictions], probabilities.max(axis=1)
    )
    assert model.predict_proba([]).shape == (0, len(model.classes))
    assert model.predict([]) == model.baseline_predict([]) == []


def test_classification_calibrates_on_clean_dev_and_abstains_for_a_blank_key():
    model = _fitted()
    assert model.temperature > 0
    assert "qzx" not in model.vectorizer.vocabulary_
    known_labels = [model.classes.index(label) for label in DEV_LABELS]
    dev_features = model.vectorizer.transform(DEV_KEYS)
    uncalibrated = softmax(model.head.decision_function(dev_features), axis=1)
    calibrated = model.predict_proba(DEV_KEYS)
    rows = range(len(DEV_KEYS))
    assert (
        -np.log(calibrated[rows, known_labels]).mean()
        <= -np.log(uncalibrated[rows, known_labels]).mean()
    )

    prediction = model.predict([""])[0]
    assert prediction.confidence < model.threshold
    assert prediction.needs_review
    assert prediction.label is None
    assert prediction.top_label in model.classes


def test_classification_label_noise_is_seeded_and_keeps_training_input_unchanged():
    original_labels = TRAIN_LABELS.copy()
    first = _fitted(label_noise=0.25)
    second = _fitted(label_noise=0.25)
    assert first.train_count == len(original_labels)
    assert first.noise_count == round(len(original_labels) * 0.25)
    assert first.classes == tuple(sorted(set(original_labels)))
    assert TRAIN_LABELS == original_labels
    np.testing.assert_array_equal(first.predict_proba(DEV_KEYS), second.predict_proba(DEV_KEYS))


def test_classification_artifact_serves_both_module_entry_points(tmp_path: Path):
    model = _fitted("hybrid")
    path = tmp_path / "nested" / "model.joblib"
    save_classifier(model, path)
    restored = load_classifier(path)
    np.testing.assert_array_equal(
        restored.predict_proba(DEV_KEYS, np.eye(3)), model.predict_proba(DEV_KEYS, np.eye(3))
    )
    assert restored.baseline_predict(DEV_KEYS, np.eye(3)) == DEV_LABELS

    backend_directory = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from sys import argv; "
            "from nlp.classifier import load_classifier; "
            "print(load_classifier(Path(argv[1])).representation)",
            str(path),
        ],
        cwd=backend_directory,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "hybrid"
