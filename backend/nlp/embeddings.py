"""Pinned multilingual sentence encoders and a local, content-addressed vector cache."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import numpy as np
import yaml
from httpx import HTTPError

ROOT = Path(__file__).resolve().parents[2]
CACHE_FORMAT = 1
_ENCODE_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class ModelSpec:
    repository: str
    revision: str
    dimension: int
    uses_prefix: bool = False
    dense_module: bool = False


MODEL_SPECS = {
    "minilm": ModelSpec(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        384,
    ),
    "e5-small": ModelSpec(
        "intfloat/multilingual-e5-small",
        "fd1525a9fd15316a2d503bf26ab031a61d056e98",
        384,
        uses_prefix=True,
    ),
    "e5-base": ModelSpec(
        "intfloat/multilingual-e5-base",
        "d13f1b27baf31030b7fd040960d60d909913633f",
        768,
        uses_prefix=True,
    ),
    "labse": ModelSpec(
        "sentence-transformers/LaBSE",
        "836121a0533e5664b21c7aacc5d22951f2b8b25b",
        768,
        dense_module=True,
    ),
}

_COMMON_FILES = (
    "config.json",
    "model.safetensors",
    "modules.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "1_Pooling/config.json",
)
_OPTIONAL_FILES = (
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "vocab.txt",
)


class EmbeddingUnavailable(RuntimeError):
    """A candidate's local weights or CPU runtime could not be used."""


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    vectors: np.ndarray
    milliseconds_per_text: float | None
    cache_hit: bool
    path: Path | None = None


def model_directory() -> Path:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return ROOT / config["paths"]["models"] / "embeddings"


def _snapshot(model_key: str, model_dir: Path) -> Path:
    return model_dir / model_key / MODEL_SPECS[model_key].revision


def _required_files(spec: ModelSpec) -> tuple[str, ...]:
    if spec.dense_module:
        return (*_COMMON_FILES, "2_Dense/config.json", "2_Dense/model.safetensors")
    return _COMMON_FILES


def _snapshot_exists(model_key: str, path: Path) -> bool:
    return all((path / name).is_file() for name in _required_files(MODEL_SPECS[model_key]))


def download_models(model_dir: Path, model_keys: Sequence[str]) -> dict[str, str]:
    """Fetch only published weights and tokenizer/config files at trusted revisions."""
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError as error:
        raise EmbeddingUnavailable(
            "Install the optional CPU embedding dependencies first."
        ) from error

    failures = {}
    for key in model_keys:
        spec = MODEL_SPECS[key]
        destination = _snapshot(key, model_dir)
        if not _snapshot_exists(key, destination):
            print(f"Downloading {spec.repository} at {spec.revision[:12]}…", flush=True)
            try:
                snapshot_download(
                    repo_id=spec.repository,
                    revision=spec.revision,
                    local_dir=destination,
                    allow_patterns=[*_required_files(spec), *_OPTIONAL_FILES],
                    max_workers=2,
                    token=False,
                )
            except (HfHubHTTPError, HTTPError, OSError, RuntimeError) as error:
                failures[key] = f"{type(error).__name__}: {error}"
                continue
        if not _snapshot_exists(key, destination):
            failures[key] = "The model snapshot is missing required files."
        else:
            print(f"Ready {key}: {destination}", flush=True)
    return failures


@lru_cache(maxsize=1)
def _local_encoder(model_key: str, model_dir: Path):
    path = _snapshot(model_key, model_dir)
    if not _snapshot_exists(model_key, path):
        raise EmbeddingUnavailable(f"Local weights for {model_key} are missing. Run make models.")
    try:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        return SentenceTransformer(
            str(path),
            device="cpu",
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={"use_safetensors": True},
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise EmbeddingUnavailable(
            f"Could not load the local CPU encoder for {model_key}."
        ) from error


def encode_texts(
    model_key: str,
    texts: Sequence[str],
    model_dir: Path,
    *,
    prefix: str = "query",
    batch_size: int = 32,
    cpu_threads: int | None = None,
) -> np.ndarray:
    """Encode redacted strings using local weights, without persisting their text."""
    spec = MODEL_SPECS[model_key]
    if prefix not in {"query", "passage"}:
        raise ValueError("Embedding prefix must be 'query' or 'passage'.")
    if not texts:
        return np.empty((0, spec.dimension), dtype=np.float32)
    inputs = [f"{prefix}: {text}" if spec.uses_prefix else text for text in texts]
    try:
        # PyTorch thread settings are process-wide. Keep changes and inference together.
        with _ENCODE_LOCK:
            encoder = _local_encoder(model_key, model_dir.resolve())
            threads = cpu_threads if cpu_threads is not None else min(4, os.cpu_count() or 1)
            torch = sys.modules.get("torch")
            if torch is not None and torch.get_num_threads() != threads:
                torch.set_num_threads(threads)
            vectors = np.asarray(
                encoder.encode(
                    inputs,
                    batch_size=batch_size,
                    show_progress_bar=len(texts) >= 5000,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    prompt="",
                ),
                dtype=np.float32,
            )
    except EmbeddingUnavailable:
        raise
    except (OSError, RuntimeError) as error:
        raise EmbeddingUnavailable(f"The local CPU encoder for {model_key} failed.") from error
    if not _valid_vectors(vectors, len(texts), spec.dimension):
        raise EmbeddingUnavailable(f"The encoder for {model_key} returned invalid vectors.")
    return vectors


def _valid_vectors(vectors: np.ndarray, rows: int, dimension: int) -> bool:
    return bool(
        vectors.shape == (rows, dimension)
        and vectors.dtype == np.float32
        and np.isfinite(vectors).all()
    )


def _cache_key(spec: ModelSpec, texts: Sequence[str], prefix: str, batch_size: int) -> str:
    digest = sha256(
        f"{CACHE_FORMAT}:{spec.repository}:{spec.revision}:{prefix}:{batch_size}:dedup".encode()
    )
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()[:32]


def cached_embedding_path(
    model_key: str,
    texts: Sequence[str],
    cache_dir: Path,
    *,
    prefix: str = "query",
    batch_size: int = 32,
) -> Path:
    """Identify an ordered text batch's local cache without running the encoder."""
    return (
        cache_dir
        / model_key
        / f"{_cache_key(MODEL_SPECS[model_key], texts, prefix, batch_size)}.npy"
    )


def embedding_vectors(
    model_key: str,
    texts: Sequence[str],
    cache_dir: Path,
    model_dir: Path,
    *,
    prefix: str = "query",
    batch_size: int = 32,
) -> EmbeddingBatch:
    """Return precomputed vectors or persist a complete fresh encoding atomically."""
    if prefix not in {"query", "passage"}:
        raise ValueError("Embedding prefix must be 'query' or 'passage'.")
    spec = MODEL_SPECS[model_key]
    vector_path = cached_embedding_path(
        model_key, texts, cache_dir, prefix=prefix, batch_size=batch_size
    )
    model_cache = vector_path.parent
    timing_path = vector_path.with_suffix(".json")
    if vector_path.is_file():
        try:
            cached = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError, EOFError):
            cached = None
        if cached is not None and _valid_vectors(cached, len(texts), spec.dimension):
            try:
                latency = float(json.loads(timing_path.read_text(encoding="utf-8"))["ms_per_text"])
                if latency < 0 or not np.isfinite(latency):
                    latency = None
            except (OSError, ValueError, KeyError, TypeError):
                latency = None
            return EmbeddingBatch(cached, latency, True, vector_path)
        del cached

    unique = list(dict.fromkeys(texts))
    if len(unique) > 8192:
        # Save completed pieces so an interrupted full-corpus run can resume.
        pieces = []
        timings = []
        for start in range(0, len(unique), 2048):
            part = unique[start : start + 2048]
            batch = embedding_vectors(
                model_key, part, cache_dir, model_dir, prefix=prefix, batch_size=batch_size
            )
            pieces.append(batch.vectors)
            if batch.milliseconds_per_text is not None:
                timings.append(batch.milliseconds_per_text * len(part))
            print(
                f"{model_key} corpus cache: {min(start + len(part), len(unique)):,}/{len(unique):,} unique texts.",
                flush=True,
            )
        vectors = np.concatenate(pieces, axis=0)
        latency = sum(timings) / len(texts) if len(timings) == len(pieces) else None
    else:
        # Warm the model before timing so the benchmark excludes weight loading.
        if texts:
            encode_texts(model_key, unique[:1], model_dir, prefix=prefix, batch_size=1)
        start = perf_counter()
        vectors = encode_texts(model_key, unique, model_dir, prefix=prefix, batch_size=batch_size)
        latency = 1000 * (perf_counter() - start) / len(texts) if texts else None
    if len(unique) < len(texts):
        index = {text: position for position, text in enumerate(unique)}
        vectors = vectors[[index[text] for text in texts]]
    model_cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_cache) as temporary:
        staged = Path(temporary)
        np.save(staged / "vectors.npy", vectors, allow_pickle=False)
        (staged / "timing.json").write_text(
            json.dumps({"ms_per_text": latency}) + "\n", encoding="utf-8", newline="\n"
        )
        (staged / "vectors.npy").replace(vector_path)
        (staged / "timing.json").replace(timing_path)
    return EmbeddingBatch(vectors, latency, False, vector_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download the pinned model snapshots.")
    download.add_argument("--model", action="append", choices=MODEL_SPECS)
    download.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    try:
        failures = download_models(
            args.model_dir or model_directory(), args.model or tuple(MODEL_SPECS)
        )
    except EmbeddingUnavailable as error:
        parser.exit(1, f"{error}\n")
    for key, error in failures.items():
        print(f"Unavailable {key}: {error}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
