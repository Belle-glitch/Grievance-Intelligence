# Synthetic grievance data card

## Scope and intended use

Every complaint, identifier, block, cell, service history, and outcome is synthetic. The corpus supports offline development and evaluation of repeat-complaint detection, text processing, and intervention tracking in a demo inspired by the MP CM Helpline 181. The geography consists of schematic hexagons around approximate district reference points from [OpenAdminData’s Madhya Pradesh district records](https://openadmindata.org/in/states/madhya-pradesh-in26/).

The default seed `181` generates 6,000 complaints for development and 60,000 for the demo. Both cover 52 weeks from 6 January 2025 through 4 January 2026 across Gwalior, Bhind, Morena, Datia, and Shivpuri. Each district has three fictional blocks and 12 cells. The generator weights water-related reports toward hot months and all reports toward weekdays. Water services include handpumps, pipelines, tankers, water quality, supply timing, and billing/connection. The municipal-services catalog adds street lighting.

## Text and labels

- Each row has a labeled language style, service, issue, channel, and template. Language weights target 43% Hindi, 20% English, and 37% Hinglish. Hindi uses Devanagari, and Hinglish uses romanized Hindi with English phrases.
- The generator combines 78 templates with issue, timing, place, impact, request, and cause clauses. It samples spelling variants, dropped matras, typos, SMS shorthand, mixed numerals, missing punctuation, all-caps, and terse or rambling forms. The configuration keeps mode probabilities by language in `backend/datagen/phrases.yaml`.
- Stable template IDs define train, development, and test splits. Clause vocabularies are shared across splits. For validation that goes beyond template structure, the separate 200-case authored hard set has 80 Hindi, 50 English, and 70 Hinglish complaints and covers all 18 water-service issue types in each style. Its gold labels lack independent annotation. Reserve it for final evaluation.
- Exactly 25% of generated rows contain fictional identifiers. Names are invented, email addresses use `example.invalid`, and the phone and Aadhaar-like numbers use deliberately invalid zero prefixes. The separate label file records the exact value and offsets after text perturbation. Use these fields for local redaction evaluation.

## Planted outcomes

The truth table defines eight cause-bearing scenarios, three transient high-volume decoys, and three matched controls. Each scenario specifies its cell, service, active weeks, and planted cause or control kind. The profiles create recognizable signals in text and lifecycle history, including stock shortages, slow visits, failed patches, incomplete contractor work, routing transfers, early boilerplate closures, summer evening capacity problems, and a tanker schedule disruption in weeks 50–52.

A duplicate shares the original incident and is filed while that incident's first complaint is still open. A repeat has the same service, issue, and asset at the same location and begins a new incident after closure. Reopening is also tracked on the original ticket. Three midyear interventions lower planted recurrence and reopen probabilities at their treated cells while matched controls retain their original profiles.

## Generate and inspect

```sh
make data-small
make data
make test-phase1
```

The small command prints 15 examples, five per language. Open `data/raw/small/grid_cells.geojson` to inspect the schematic map, and use `manifest.json` in either output directory to check the counts and SHA-256 hashes. The [data contract](CONTRACTS.md#synthetic-corpus) describes each file. Run `python scripts/tasks.py data-small`, `python scripts/tasks.py data`, or `python scripts/tasks.py test-phase1` on hosts without Make.

## Limits

Language, seasonal rhythms, closure habits, and intervention effects come from chosen simulation rules. Short complaints can be ambiguous, and the synthetic identifier formats cover a limited range of real-world names and contact patterns. The snapshot records up to one reopening per ticket. Evaluations on the generated corpus measure whether code recovers planted behavior. Operational estimates require separately authorized, de-identified records and independent review.
