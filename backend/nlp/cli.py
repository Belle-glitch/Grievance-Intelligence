"""Inspect a complaint through the local text hygiene pipeline."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from .hygiene import LANGUAGE_MODEL_FILENAME, phase2_artifacts
from .language import LanguageModel
from .pipeline import analyze_complaint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="Show the redacted text and its analysis.")
    analyze.add_argument("text", help="Complaint text")
    analyze.add_argument("--model", type=Path, help="Use this locally fitted language model.")
    analyze.add_argument("--location", help="Synthetic ward cell, such as GWALIOR-01.")
    analyze.add_argument(
        "--at", type=datetime.fromisoformat, help="Complaint time in ISO 8601 with a timezone."
    )
    args = parser.parse_args()

    path = args.model or phase2_artifacts() / LANGUAGE_MODEL_FILENAME
    model = None
    if args.model is not None or path.is_file():
        try:
            model = LanguageModel.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            parser.error("Could not load the language model. Run make eval-hygiene to rebuild it.")

    try:
        analysis = analyze_complaint(
            args.text, model=model, location_key=args.location, created_at=args.at
        )
    except ValueError as error:
        parser.error(str(error))
    result = analysis.text
    print(f"Language style: {result.language_style}")
    print(f"Normalized text: {result.normalized_text}")
    print(f"Phonetic key: {result.phonetic_key}")
    print(f"Redacted text: {result.redacted_text}")
    tags = ", ".join(f"[{span.kind}]" for span in result.redaction_spans)
    print(f"Redaction tags: {tags or 'none'}")
    prediction = analysis.taxonomy
    print(f"Taxonomy: {prediction.label if prediction and prediction.label else 'needs review'}")
    if prediction is not None:
        if prediction.confidence is None:
            print("Category source: short phrase match")
        else:
            print(f"Taxonomy confidence: {prediction.confidence:.1%}")
    print("Nearest past complaints (synthetic):")
    for row in analysis.nearest:
        print(
            f"  {row.complaint_id} · {row.location_key} · {row.similarity:.2f} · {row.text_redacted}"
        )
    if not analysis.nearest:
        print("  None available for this complaint.")
    suggestion = analysis.suggested_link
    if suggestion:
        print(
            f"Suggested link: {suggestion.relation} to {suggestion.prior_complaint_id} ({suggestion.score:.2f})"
        )
        for label, value in (
            ("Duplicate thread", suggestion.duplicate_thread_id),
            ("Repeat chain", suggestion.repeat_chain_id),
            ("Candidate hotspot key", suggestion.candidate_hotspot_key),
        ):
            if value:
                print(f"  {label}: {value}")
    else:
        reason = {
            "archive_unavailable": "Build the local archive with make eval-nlp.",
            "location_required": "A synthetic ward cell is needed for linking.",
            "taxonomy_needs_review": "Service classification needs review.",
            "empty_complaint": "No issue text to link.",
        }.get(analysis.history_status, "No eligible historical match.")
        print(f"Suggested link: {reason}")
    print("Cause evidence (advisory):")
    for cause in analysis.cause_evidence:
        for span in cause.spans:
            print(f"  {cause.cause_code} · {span.source}[{span.start}:{span.end}] · {span.text}")
    if not analysis.cause_evidence:
        print("  No cause cue found.")


if __name__ == "__main__":
    main()
