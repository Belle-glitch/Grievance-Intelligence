"""Calibrated taxonomy classification with optional cached sentence embeddings."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack, issparse
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

ARTIFACT_VERSION = 1
REPRESENTATIONS = ("char-ngram", "embedding", "hybrid")
_BLOCK_SCALE = np.float32(2**-0.5)


@dataclass(frozen=True, slots=True)
class Classification:
    top_label: str
    confidence: float | None
    label: str | None

    @property
    def needs_review(self) -> bool:
        return self.label is None


def _features(
    representation: str,
    vectorizer: TfidfVectorizer | None,
    keys: Sequence[str],
    embeddings: np.ndarray | None,
) -> np.ndarray | csr_matrix:
    if representation == "char-ngram":
        return vectorizer.transform(keys)

    if embeddings is None:
        raise ValueError(f"The {representation} representation requires cached embeddings.")
    embedding_rows = np.asarray(embeddings, dtype=np.float32)
    if embedding_rows.ndim != 2 or embedding_rows.shape[0] != len(keys):
        raise ValueError("Provide one embedding row per phonetic key.")
    unit_embeddings = normalize(embedding_rows, norm="l2")
    if representation == "embedding":
        return unit_embeddings

    unit_embeddings *= _BLOCK_SCALE
    char_rows = vectorizer.transform(keys) * _BLOCK_SCALE
    return hstack((char_rows, csr_matrix(unit_embeddings)), format="csr", dtype=np.float32)


def _logits(head: LinearSVC, features: np.ndarray | csr_matrix) -> np.ndarray:
    scores = head.decision_function(features)
    if scores.ndim == 1:
        scores = np.column_stack((-scores / 2, scores / 2))
    return scores


def _calibrate(logits: np.ndarray, labels: Sequence[str], classes: np.ndarray) -> float:
    target = np.searchsorted(classes, labels)
    row_indices = np.arange(len(labels))

    def objective(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[row_indices, target]))

    fitted = minimize_scalar(objective, bounds=(-3, 3), method="bounded")
    if not fitted.success:
        raise RuntimeError("Temperature calibration failed on the development split.")
    return float(np.exp(fitted.x))


def _inject_noise(
    labels: Sequence[str], classes: tuple[str, ...], rate: float, seed: int
) -> tuple[list[str], int]:
    reserved = {}
    for position, label in enumerate(labels):
        reserved.setdefault(label, position)
    eligible = [position for position, label in enumerate(labels) if position != reserved[label]]
    noise_count = min(round(rate * len(labels)), len(eligible))
    rng = Random(seed)
    noisy = list(labels)
    alternatives = {label: [other for other in classes if other != label] for label in classes}
    for position in rng.sample(eligible, noise_count):
        noisy[position] = rng.choice(alternatives[labels[position]])
    return noisy, noise_count


@dataclass(frozen=True, slots=True)
class TaxonomyClassifier:
    representation: str
    vectorizer: TfidfVectorizer | None
    head: LinearSVC
    temperature: float
    threshold: float
    prototype_features: np.ndarray | csr_matrix
    prototype_starts: tuple[int, ...]
    noise_count: int
    train_count: int

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(self.head.classes_.tolist())

    def predict_proba(
        self, keys: Sequence[str], embeddings: np.ndarray | None = None
    ) -> np.ndarray:
        """Return calibrated distributions in `classes` order."""
        if len(keys) == 0:
            return np.empty((0, len(self.classes)))
        features = _features(self.representation, self.vectorizer, keys, embeddings)
        return softmax(_logits(self.head, features) / self.temperature, axis=1)

    def predict(
        self, keys: Sequence[str], embeddings: np.ndarray | None = None
    ) -> list[Classification]:
        probabilities = self.predict_proba(keys, embeddings)
        best = probabilities.argmax(axis=1)
        classes = self.classes
        predictions = []
        for row, index in zip(probabilities, best, strict=True):
            top_label = classes[index]
            confidence = float(row[index])
            label = top_label if confidence >= self.threshold else None
            predictions.append(Classification(top_label, confidence, label))
        return predictions

    def baseline_predict(
        self, keys: Sequence[str], embeddings: np.ndarray | None = None
    ) -> list[str]:
        """Return the classes of the closest authored prototypes by cosine similarity."""
        if len(keys) == 0:
            return []
        features = _features(self.representation, self.vectorizer, keys, embeddings)
        similarities = features @ self.prototype_features.T
        if issparse(similarities):
            similarities = similarities.toarray()
        by_class = np.maximum.reduceat(similarities, self.prototype_starts, axis=1)
        return self.head.classes_[by_class.argmax(axis=1)].tolist()


def fit_classifier(
    train_keys: Sequence[str],
    train_labels: Sequence[str],
    dev_keys: Sequence[str],
    dev_labels: Sequence[str],
    *,
    prototype_keys: Mapping[str, Sequence[str]],
    seed: int,
    label_noise: float = 0.05,
    threshold: float = 0.65,
    representation: str = "char-ngram",
    train_embeddings: np.ndarray | None = None,
    dev_embeddings: np.ndarray | None = None,
    prototype_embeddings: Mapping[str, np.ndarray] | None = None,
) -> TaxonomyClassifier:
    """Fit features and a noisy-label head on train, then calibrate on clean dev."""
    classes = tuple(sorted(set(train_labels)))
    if len(classes) < 2 or not len(dev_labels):
        raise ValueError(
            "Classifier training requires multiple train classes and development rows."
        )
    if len(train_keys) != len(train_labels) or len(dev_keys) != len(dev_labels):
        raise ValueError("Provide one label per text row.")
    if not set(dev_labels).issubset(classes):
        raise ValueError("A clean development label is absent from the training split.")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown classification representation {representation!r}.")
    if not 0 <= label_noise <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Label noise and the abstention threshold must be between zero and one.")
    if any(not prototype_keys.get(label) for label in classes):
        raise ValueError("Provide authored prototype examples for each training class.")

    vectorizer = None
    if representation != "embedding":
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            sublinear_tf=True,
            max_features=18_000,
            dtype=np.float32,
        ).fit(train_keys)
    train_features = _features(representation, vectorizer, train_keys, train_embeddings)
    noisy_labels, noise_count = _inject_noise(train_labels, classes, label_noise, seed)
    head = LinearSVC(dual="auto", random_state=seed).fit(train_features, noisy_labels)
    del train_features

    dev_features = _features(representation, vectorizer, dev_keys, dev_embeddings)
    temperature = _calibrate(_logits(head, dev_features), dev_labels, head.classes_)

    keys = []
    starts = []
    for label in classes:
        starts.append(len(keys))
        keys.extend(prototype_keys[label])
    embedded_prototypes = None
    if representation != "char-ngram":
        if prototype_embeddings is None or any(
            label not in prototype_embeddings
            or len(prototype_embeddings[label]) != len(prototype_keys[label])
            for label in classes
        ):
            raise ValueError("Provide one embedding row for each authored prototype.")
        embedded_prototypes = np.concatenate([prototype_embeddings[label] for label in classes])
    prototypes = _features(representation, vectorizer, keys, embedded_prototypes)
    return TaxonomyClassifier(
        representation,
        vectorizer,
        head,
        temperature,
        threshold,
        prototypes,
        tuple(starts),
        noise_count,
        len(train_labels),
    )


def save_classifier(model: TaxonomyClassifier, path: Path) -> None:
    """Publish a trusted, versioned local model file atomically."""
    payload = {
        "version": ARTIFACT_VERSION,
        "representation": model.representation,
        "vectorizer": model.vectorizer,
        "head": model.head,
        "temperature": model.temperature,
        "threshold": model.threshold,
        "prototype_features": model.prototype_features,
        "prototype_starts": model.prototype_starts,
        "noise_count": model.noise_count,
        "train_count": model.train_count,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        joblib.dump(payload, staged, compress=3)
        staged.replace(path)


def load_classifier(path: Path) -> TaxonomyClassifier:
    """Load a classifier artifact generated locally by `save_classifier`."""
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("version") != ARTIFACT_VERSION:
        raise ValueError("Unsupported taxonomy classifier artifact. Run make eval-nlp to refit.")
    payload.pop("version")
    return TaxonomyClassifier(**payload)
