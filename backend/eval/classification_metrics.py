"""Score calibrated and forced predictions on labeled complaint partitions."""

from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from backend.eval.classification_data import Example


def _summary(
    gold: np.ndarray,
    top: np.ndarray,
    confidence: np.ndarray,
    baseline: np.ndarray,
    threshold: float,
) -> dict:
    labels = sorted(set(gold))
    right = top == gold
    accepted = confidence >= threshold
    counts = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        float(np.mean(counts == bucket))
        * abs(
            float(np.mean(right[counts == bucket])) - float(np.mean(confidence[counts == bucket]))
        )
        for bucket in range(10)
        if np.any(counts == bucket)
    )
    return {
        "rows": len(gold),
        "macro_f1": float(f1_score(gold, top, labels=labels, average="macro", zero_division=0)),
        "zero_shot_macro_f1": float(
            f1_score(gold, baseline, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1_with_abstention": float(
            f1_score(
                gold,
                np.where(accepted, top, "needs_review"),
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "coverage": float(np.mean(accepted)),
        "abstention_rate": float(np.mean(~accepted)),
        "precision_at_coverage": float(np.mean(right[accepted])) if np.any(accepted) else None,
        "ece": ece,
    }


def score_predictions(
    rows: list[Example],
    probabilities: np.ndarray,
    classes: tuple[str, ...],
    baseline: list[str],
    threshold: float,
) -> dict:
    gold = np.asarray([row.label for row in rows])
    styles = np.asarray([row.style for row in rows])
    top = np.asarray(classes)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    baseline = np.asarray(baseline)
    correct = top == gold
    labels = sorted(set(classes) | set(gold))
    errors = Counter(zip(gold[~correct].tolist(), top[~correct].tolist(), strict=True))
    return {
        "overall": _summary(gold, top, confidence, baseline, threshold),
        "by_style": {
            style: _summary(
                gold[selected], top[selected], confidence[selected], baseline[selected], threshold
            )
            for style in sorted(set(styles))
            if np.any(selected := styles == style)
        },
        "confusion_matrix": {
            "labels": labels,
            "counts": confusion_matrix(gold, top, labels=labels).tolist(),
        },
        "top_error_modes": [
            {"expected": actual, "predicted": predicted, "count": count}
            for (actual, predicted), count in errors.most_common(8)
        ],
    }
