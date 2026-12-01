from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from backend.eval.embedding_bakeoff import choose_embedding, evaluate_embeddings, run_bakeoff
from backend.nlp import embeddings


def test_encoder_choice_uses_development_quality_and_latency() -> None:
    def result(dev, held, latency):
        metrics = ("duplicate_f1", "taxonomy_accuracy", "cluster_purity")
        return {
            "status": "measured",
            "selection": dict.fromkeys(metrics, dev),
            "overall": dict.fromkeys(metrics, held),
            "milliseconds_per_text": latency,
        }

    assert (
        choose_embedding(
            {
                "minilm": result(0.8, 0.6, 20),
                "e5-small": result(0.7, 0.9, 10),
                "labse": result(0.9, 1.0, 101),
            }
        )
        == "minilm"
    )


def test_local_encoder_uses_e5_prefix_and_the_disk_cache_is_content_addressed(
    monkeypatch, tmp_path: Path
) -> None:
    encoded = []

    class TestEncoder:
        def encode(self, texts, **options):
            assert options["normalize_embeddings"] is True
            assert options["prompt"] == ""
            encoded.append(texts)
            values = np.zeros((len(texts), 384), dtype=np.float32)
            values[:, 0] = 1
            return values

    monkeypatch.setattr(embeddings, "_local_encoder", lambda *_: TestEncoder())
    cache_dir = tmp_path / "cache"
    model_dir = tmp_path / "models"
    complaints = ["handpump broken", "paani band"]
    first = embeddings.embedding_vectors("e5-small", complaints, cache_dir, model_dir)
    assert not first.cache_hit
    assert first.milliseconds_per_text >= 0
    assert encoded == [["query: handpump broken"], ["query: handpump broken", "query: paani band"]]
    reused = embeddings.embedding_vectors("e5-small", complaints, cache_dir, model_dir)
    assert reused.cache_hit
    assert reused.milliseconds_per_text == first.milliseconds_per_text
    assert np.array_equal(reused.vectors, first.vectors)
    assert len(encoded) == 2
    passage = embeddings.embedding_vectors(
        "e5-small", complaints, cache_dir, model_dir, prefix="passage"
    )
    assert not passage.cache_hit
    assert encoded[-1] == ["passage: handpump broken", "passage: paani band"]
    assert len(list(cache_dir.rglob("*.npy"))) == 2
    assert all("handpump" not in path.read_text() for path in cache_dir.rglob("*.json"))


def test_download_restricts_weights_to_the_pinned_safe_snapshot(
    monkeypatch, tmp_path: Path
) -> None:
    import sys

    requests = []

    def download(**request):
        requests.append(request)
        destination = request["local_dir"]
        for filename in request["allow_patterns"]:
            path = destination / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test file")
        return str(destination)

    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = download
    errors = ModuleType("huggingface_hub.errors")
    errors.HfHubHTTPError = type("HfHubHTTPError", (RuntimeError,), {})
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)

    assert embeddings.download_models(tmp_path, ["labse"]) == {}
    assert len(requests) == 1
    request = requests[0]
    spec = embeddings.MODEL_SPECS["labse"]
    assert request["revision"] == spec.revision
    assert request["repo_id"] == spec.repository
    assert request["token"] is False
    assert "2_Dense/model.safetensors" in request["allow_patterns"]
    assert all(not path.endswith(".bin") for path in request["allow_patterns"])
    assert embeddings.download_models(tmp_path, ["labse"]) == {}
    assert len(requests) == 1


def test_bakeoff_metrics_use_held_out_pairs_and_cause_rows() -> None:
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1]] * 3, dtype=np.float32)
    labels = ["handpump", "handpump", "tanker", "tanker"] * 3
    splits = ["train"] * 4 + ["dev"] * 4 + ["test"] * 4
    styles = ["hi", "en", "en", "hinglish"] * 3
    causes = [None] * 8 + ["parts", "parts", "schedule", "schedule"]
    pairs = [(4, 5, 1), (4, 6, 0), (8, 9, 1), (8, 10, 0), (11, 10, 1), (0, 8, 0)]

    report = evaluate_embeddings(vectors, labels, splits, styles, pairs, causes, seed=181)

    assert report["duplicate_dev_pairs"] == 2
    assert report["linear_probe_train_rows"] == 4
    assert report["overall"]["duplicate_pairs"] == 3
    assert report["overall"]["duplicate_f1"] == 1
    assert report["overall"]["taxonomy_accuracy"] == 1
    assert report["overall"]["cluster_purity"] == 1
    assert report["by_style"]["hi"]["duplicate_pairs"] == 2
    assert report["by_style"]["hinglish"]["duplicate_f1"] == 1
    assert report["by_style"]["en"]["duplicate_f1"] is None


def test_missing_weights_produce_reasons_and_no_fabricated_scores(tmp_path: Path) -> None:
    reports = run_bakeoff(
        ["nal band"],
        ["path"],
        ["test"],
        ["hinglish"],
        [],
        [None],
        model_dir=tmp_path / "models",
        cache_dir=tmp_path / "vectors",
        seed=181,
    )
    assert set(reports) == set(embeddings.MODEL_SPECS)
    assert all(row["status"] == "unavailable" and row["reason"] for row in reports.values())
    assert all("overall" not in row for row in reports.values())
    assert choose_embedding(reports) is None
    with pytest.raises(embeddings.EmbeddingUnavailable, match="weights.*missing"):
        embeddings.encode_texts("minilm", ["water is out"], tmp_path)
