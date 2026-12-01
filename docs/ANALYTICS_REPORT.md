# Grievance analytics evaluation

The full synthetic corpus contains 60,000 complaints. The operational inputs included 11,740 observed reopenings and 9,344 text-corroborated repeat suggestions. Together these marked 17,469 distinct complaints with recurrence evidence.

## Hotspots, likely causes and closure review

- Hotspot precision 72.7% and recall 100.0% (8/8 planted cases, 11 proposed).
- Cause top-1 accuracy 100.0% and top-2 accuracy 100.0% across 8 planted cases.
- Decoys rejected 3/3. Matched controls selected 3/3.
- Closure-flag precision 99.8% and recall 27.8% (1,856 true positives among 1,859 flags).

The hotspot recall target of 85% was met. The top-two cause accuracy target of 75% was met. The decoy rejection target was met. A hotspot match requires a shared service and ward with a predicted window overlapping the planted interval. Missing hotspots count as misses for cause accuracy. Matched controls contribute to false positives when selected. Closure precision and recall use simulated unverified-closure labels.

Confidence calibration held out each location in turn across 8 cases at 8 locations. Multiclass Brier score was 1.12e-08, log loss 6.28e-05, and expected calibration error 6.28e-05. Published findings use temperature 0.060 fitted on the labeled cases. The small synthetic sample limits calibration claims.

## Alert lead time

There were 39 weekly signals and 97 monthly baseline signals across all locations. Weekly signals can fire provisionally on week-to-date counts with a minimum of two elapsed days, enough reports, and a stronger count threshold. The lead compares the first weekly signal after planted onset with the first completed calendar-month signal and uses elapsed calendar days.

| Emerging issue | Weekly alert | Days from onset | Monthly alert | Days from onset | Lead | 14-day target |
| --- | --- | ---: | --- | ---: | ---: | --- |
| H08 · tanker · DATIA-10 | 2025-12-16 (W50) | 1 | 2025-12-31 (W52) | 16 | 15 days | met |

The 14-day early-detection target was met.

## Highest-severity case files

| Case | Severity | Top likely cause | Highest-ranked intervention |
| --- | ---: | --- | --- |
| HS-handpump-GWALIOR-01 | 0.876 | PARTS_MATERIAL_SHORTAGE | PARTS_COUNT |
| HS-handpump-GWALIOR-02 | 0.868 | TEMPORARY_FIX_NOT_PERMANENT | PATCH_RECHECK |
| HS-pipeline-MORENA-05 | 0.859 | TEMPORARY_FIX_NOT_PERMANENT | PATCH_RECHECK |

The report verified 30 exact offsets across redacted cause examples and checked 7 planted identifiers associated with those examples. The intervention library supplies 20 operations with owner roles, steps and success measures.

## Emerging themes

HDBSCAN found 44 themes across services over the last 8 weeks using the local e5-small vectors. The analysis excluded 166 complaints with their own text evidence for an established hotspot cause. Theme names are stored locally.

The seeded fixture also informed detector development. These measurements describe the simulated patterns and the reported cutoff. Findings and interventions are advisory.
