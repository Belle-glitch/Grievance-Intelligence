"""Write the Phase 3 model card from measured evaluation output."""

from pathlib import Path


def _number(value: float | None, precision: int = 3) -> str:
    return "—" if value is None else f"{value:.{precision}f}"


def _label(value: str) -> str:
    return value.rsplit("/", 1)[-1].replace("_", " ")


def write_model_card(report: dict, path: Path) -> None:
    selected = report["selected_embedding"]
    representation = f"hybrid with `{selected}`" if selected else "character n-gram TF-IDF"
    lines = [
        "# Model card",
        "",
        f"The local CLI uses {representation}. It abstains below a calibrated confidence of {report['confidence_threshold']:.0%}.",
        "Phase 3 results come from synthetic grievances and an authored synthetic holdout. The classifier is intended for advisory review of water and street-lighting complaints.",
        "",
        "## Embedding bake-off",
        "",
        f"All candidates use the same {report['bakeoff_rows']:,} sampled synthetic reports. Development metrics rank the candidates and set duplicate thresholds. The table reports quality on held-out test templates. CPU timings are warm singleton means on development examples.",
        "",
        "| Candidate | Style | Duplicate F1 | Probe accuracy | Cause purity | CPU ms |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    missing = []
    for key, result in report["bakeoff"].items():
        candidate = f"[{key}](https://huggingface.co/{result['repository']})"
        if result["status"] != "measured":
            lines.append(f"| {candidate} | Unavailable | — | — | — | — |")
            missing.append(f"- `{key}` · {result['reason']}")
            continue
        groups = {"overall": result["overall"], **result["by_style"]}
        for style, values in groups.items():
            metrics = [
                _number(values.get(metric))
                for metric in ("duplicate_f1", "taxonomy_accuracy", "cluster_purity")
            ]
            latency = (
                result["milliseconds_per_text"]
                if style == "overall"
                else result["milliseconds_by_style"].get(style)
            )
            lines.append(
                f"| {candidate if style == 'overall' else key} | {style} | {' | '.join(metrics)} | {_number(latency, 2)} |"
            )
    if missing:
        lines.extend(["", *missing])
    if report["embedding_issue"]:
        lines.extend(["", report["embedding_issue"]])

    lines.extend(
        [
            "",
            "## Representation ablation",
            "",
            "Each representation uses the same sampled training and clean calibration rows. Synthetic scores here use the same sampled held-out templates. The authored holdout is scored in full.",
            "",
            "| Representation | Style | Synthetic macro-F1 | Authored holdout macro-F1 |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for method, scores in report["ablation"].items():
        if scores["status"] != "measured":
            lines.append(f"| {method} | Unavailable | — | — |")
            continue
        synthetic = {"overall": scores["synthetic"]["overall"], **scores["synthetic"]["by_style"]}
        hard = {"overall": scores["hard_set"]["overall"], **scores["hard_set"]["by_style"]}
        for style, values in synthetic.items():
            lines.append(
                f"| {method} | {style} | {_number(values['macro_f1'])} | {_number(hard.get(style, {}).get('macro_f1'))} |"
            )

    lines.extend(
        [
            "",
            "## Classifier and calibration",
            "",
            "Macro-F1 averages over labels with gold support in the relevant slice. The holdout covers water services. Coverage and precision use the configured confidence threshold. ECE is the 10-bin expected calibration error of top-label confidence.",
            f"Across the full synthetic test split, {report['test_rows_with_identical_normalized_training_text']:,} rows have normalized text identical to a training row. Templates remain partitioned and draw from a shared phrase inventory.",
            "",
            "| Model and partition | Rows | Macro-F1 | Prototype F1 | Coverage | Abstention | Precision at coverage | ECE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in ("active", "fallback") if selected else ("fallback",):
        for partition in ("synthetic", "hard_set"):
            score_block = report[key][partition]
            for style, values in {
                "overall": score_block["overall"],
                **score_block["by_style"],
            }.items():
                cols = [
                    _number(values[field])
                    for field in (
                        "macro_f1",
                        "zero_shot_macro_f1",
                        "coverage",
                        "abstention_rate",
                        "precision_at_coverage",
                        "ece",
                    )
                ]
                lines.append(
                    f"| {key} {partition.replace('_', ' ')} · {style} | {values['rows']:,} | {' | '.join(cols)} |"
                )
    for key in ("active", "fallback") if selected else ("fallback",):
        scores = report[key]
        gap = scores["synthetic"]["overall"]["macro_f1"] - scores["hard_set"]["overall"]["macro_f1"]
        lines.extend(
            [
                "",
                f"The {key} macro-F1 fell by {gap:.3f} from held-out synthetic templates to the authored holdout.",
            ]
        )
    timing = report["hybrid_latency"] if selected else report["fallback"]["latency"]
    lines.extend(
        [
            "",
            f"The active pipeline took {timing['mean_ms']:.2f} ms on average and {timing['p95_ms']:.2f} ms at the 95th percentile over {timing['rows']} warm single-complaint calls.",
            "",
            "## Frequent errors and limits",
            "",
        ]
    )
    for item in report["active"]["hard_set"]["top_error_modes"][:5]:
        lines.append(
            f"- {_label(item['expected'])} predicted as {_label(item['predicted'])} in {item['count']} authored examples."
        )
    lines.extend(
        [
            "",
            "The JSON report includes confusion matrices, per-style support, abstention rates, and macro-F1 with abstentions counted as misses. The authored holdout is reserved for final scoring and has no mixed-script or street-lighting labels. Calibration on synthetic data may overstate confidence on other complaint text.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
