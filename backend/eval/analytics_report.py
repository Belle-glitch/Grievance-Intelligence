"""Render the same analysis metrics for the terminal and the project report."""

from pathlib import Path


def _value(value: float | None, spec: str = ".3f") -> str:
    return format(value, spec) if value is not None else "—"


def _target(value: bool) -> str:
    return "met" if value else "missed"


def _lead_table(report: dict) -> list[str]:
    table = [
        "| Emerging issue | Weekly alert | Days from onset | Monthly alert | Days from onset | Lead | 14-day target |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for row in report["alerts"]["by_issue"]:
        weekly = row["weekly_detected_on"]
        monthly = row["monthly_detected_on"]
        weekly_label = f"{weekly} (W{row['weekly_week']})" if weekly else "No alert"
        monthly_label = f"{monthly} (W{row['monthly_week']})" if monthly else "No alert"
        lead = f"{row['lead_days']} days" if row["lead_days"] is not None else "—"
        table.append(
            f"| {row['planted_id']} · {row['service']} · {row['location_key']} | "
            f"{weekly_label} | {_value(row['weekly_delay_days'], 'd')} | "
            f"{monthly_label} | {_value(row['monthly_delay_days'], 'd')} | {lead} | {_target(row['meets_target'])} |"
        )
    return table


def _metrics(report: dict) -> list[str]:
    hotspots = report["hotspots"]
    causes = report["causes"]
    decoys = report["decoys"]
    closures = report["closures"]
    return [
        f"Hotspot precision {_value(hotspots['precision'], '.1%')} and recall {_value(hotspots['recall'], '.1%')} "
        f"({hotspots['true_positive']}/{hotspots['expected']} planted cases, {hotspots['predicted']} proposed).",
        f"Cause top-1 accuracy {_value(causes['top_1_accuracy'], '.1%')} and top-2 accuracy "
        f"{_value(causes['top_2_accuracy'], '.1%')} across {causes['targets']} planted cases.",
        f"Decoys rejected {decoys['rejected']}/{decoys['total']}. "
        f"Matched controls selected {report['controls']['selected']}/{report['controls']['total']}.",
        f"Closure-flag precision {_value(closures['precision'], '.1%')} and recall {_value(closures['recall'], '.1%')} "
        f"({closures['true_positive']:,} true positives among {closures['predicted']:,} flags).",
    ]


def print_results(report: dict, path: Path) -> bool:
    for line in _metrics(report):
        print(line)
    for line in _lead_table(report):
        print(line)
    complete = bool(
        report["hotspots"]["expected"]
        and report["causes"]["matched_targets"]
        and report["decoys"]["total"]
        and report["closures"]["labeled_reviews"]
        and report["alerts"]["issues"]
        and report["evidence"]["verified_spans"]
        and report["top_cases"]
        and report["interventions"]
    )
    print(f"Evaluation report written to {path}.")
    print(f"Analytics checks {'passed' if complete else 'failed'}.")
    return complete


def write_report(report: dict, path: Path) -> None:
    hotspots = report["hotspots"]
    causes = report["causes"]
    decoys = report["decoys"]
    confidence = report["confidence"]
    alerts = report["alerts"]
    inputs = report["repeat_inputs"]
    evidence = report["evidence"]
    themes = report["themes"]
    lines = [
        "# Grievance analytics evaluation",
        "",
        f"The full synthetic corpus contains {report['complaints']:,} complaints. The operational inputs included "
        f"{inputs['observed_reopenings']:,} observed reopenings and {inputs['supported_repeat_links']:,} "
        f"text-corroborated repeat suggestions. Together these marked {inputs['recurrence_reports']:,} distinct complaints with recurrence evidence.",
        "",
        "## Hotspots, likely causes and closure review",
        "",
        *(f"- {metric}" for metric in _metrics(report)),
        "",
        f"The hotspot recall target of 85% was {_target(hotspots['target_met'])}. The top-two cause accuracy target of 75% was {_target(causes['target_met'])}. "
        f"The decoy rejection target was {_target(decoys['rejected'] > decoys['total'] / 2)}. A hotspot match requires a shared service and ward with a predicted window overlapping the planted interval. "
        "Missing hotspots count as misses for cause accuracy. Matched controls contribute to false positives when selected. Closure precision and recall use simulated unverified-closure labels.",
        "",
        f"Confidence calibration held out each location in turn across {confidence['samples']} cases at {confidence['locations']} locations. "
        f"Multiclass Brier score was {_value(confidence['multiclass_brier'], '.3g')}, log loss {_value(confidence['log_loss'], '.3g')}, and expected calibration error {_value(confidence['ece'], '.3g')}. "
        f"Published findings use temperature {_value(confidence['temperature'])} fitted on the labeled cases. The small synthetic sample limits calibration claims.",
        "",
        "## Alert lead time",
        "",
        f"There were {report['weekly_alert_count']} weekly signals and {report['monthly_alert_count']} monthly baseline signals across all locations. "
        "Weekly signals can fire provisionally on week-to-date counts with a minimum of two elapsed days, enough reports, and a stronger count threshold. The lead compares the first weekly signal after planted onset with the first completed calendar-month signal and uses elapsed calendar days.",
        "",
        *_lead_table(report),
        "",
        f"The 14-day early-detection target was {_target(alerts['target_met'])}.",
        "",
        "## Highest-severity case files",
        "",
        "| Case | Severity | Top likely cause | Highest-ranked intervention |",
        "| --- | ---: | --- | --- |",
        *(
            f"| {row['id']} | {row['severity']:.3f} | {row['likely_cause']} | {row['top_recommendation']} |"
            for row in report["top_cases"]
        ),
        "",
        f"The report verified {evidence['verified_spans']} exact offsets across redacted cause examples and checked "
        f"{evidence['sampled_planted_identifiers_checked']} planted identifiers associated with those examples. "
        f"The intervention library supplies {report['interventions']} operations with owner roles, steps and success measures.",
        "",
        "## Emerging themes",
        "",
    ]
    if themes["encoder"]:
        lines.append(
            f"HDBSCAN found {themes['count']} themes across services over the last {themes['lookback_weeks']} weeks "
            f"using the local {themes['encoder']} vectors. The analysis excluded {themes['explained_excluded']} "
            "complaints with their own text evidence for an established hotspot cause. Theme names are stored locally."
        )
    else:
        lines.append("Theme discovery requires compatible local Phase 4 complaint vectors.")
    lines.extend(
        [
            "",
            "The seeded fixture also informed detector development. These measurements describe the simulated patterns and the reported cutoff. Findings and interventions are advisory.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
