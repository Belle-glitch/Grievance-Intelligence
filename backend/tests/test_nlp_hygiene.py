"""Verify the redaction boundary and the Phase 2 synthetic leak gate."""

import subprocess
import sys
from pathlib import Path

from backend.eval.text_hygiene import (
    MINIMUM_RECALL,
    PlantedSpan,
    corpus_rows,
    evaluate_redaction,
    read_truth,
)
from backend.nlp.hygiene import ROOT, prepare_text


def test_prepare_text_redacts_before_building_derived_fields() -> None:
    text = "TANKER LATE TODAY | Email: demo-hygiene@example.invalid | House no. २५/B"
    result = prepare_text(text)

    assert [span.kind for span in result.redaction_spans] == ["EMAIL", "ADDRESS_NO"]
    assert result.redacted_text.endswith("Email: [EMAIL] | House no. [ADDRESS_NO]")
    for output in (result.normalized_text, result.phonetic_key, result.redacted_text):
        assert "demo-hygiene" not in output
        assert "२५/B" not in output
        assert "25/b" not in output.casefold()


def test_nlp_cli_prints_only_redacted_outputs() -> None:
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "nlp.cli", "analyze", "paani nahi | Phone 0000002345"],
        cwd=ROOT / "backend",
        capture_output=True,
        check=True,
        encoding="utf-8",
    )

    assert "0000002345" not in result.stdout
    assert "[PHONE]" in result.stdout
    assert all(
        label in result.stdout
        for label in ("Language style:", "Normalized text:", "Phonetic key:", "Redacted text:")
    )


def test_no_planted_identifiers_survive_on_the_small_export(synthetic_small: Path) -> None:
    report, training = evaluate_redaction(
        corpus_rows(synthetic_small), read_truth(synthetic_small / "planted_pii.csv")
    )
    assert report["complaints"] == 6000
    assert report["expected"] >= 1500
    assert report["leaked_spans"] == []
    assert report["recall"] >= MINIMUM_RECALL
    assert len(training) < report["complaints"]


def test_leak_report_preserves_locations_without_exposing_surviving_values() -> None:
    uncued_name = "Nirvaani Rainmer"
    text = f"{uncued_name} reports a broken tap"
    report, training = evaluate_redaction(
        [{"id": "synthetic-dev", "text_raw": text, "split": "dev", "lang_style": "en"}],
        {"synthetic-dev": [PlantedSpan(0, len(uncued_name), "PERSON", uncued_name)]},
    )

    expected = {
        "complaint_id": "synthetic-dev",
        "kind": "PERSON",
        "start": 0,
        "end": len(uncued_name),
    }
    assert report["leaked_spans"] == report["missed_spans"] == [expected]
    assert report["recall"] == 0
    assert uncued_name not in str(report)
    assert training == []
