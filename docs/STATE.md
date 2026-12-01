# Project state

## Phase 0 · Foundation

The local scaffold includes a FastAPI health endpoint and OpenAPI, a React/TypeScript shell that calls the API, an initial Alembic SQLite migration, and a shared YAML configuration. The `backend/nlp`, `backend/analytics`, `backend/datagen` and `backend/eval` packages mark the implementation boundaries for later phases. The database starts empty and the shell identifies the project as a synthetic demo.

## Run and verify

From the repository root, provision and verify the local development environment.

```sh
make setup
make test-phase0
make lint
```

In PowerShell without Make, use the equivalent task runner commands.

```powershell
python scripts/tasks.py setup
python scripts/tasks.py test-phase0
python scripts/tasks.py lint
```

Start the API and frontend in separate terminals for the manual check.

```sh
make api
```

```sh
make web
```

The equivalent Python tasks are `python scripts/tasks.py api` and `python scripts/tasks.py web`. `make demo` launches both services together.

Open `http://127.0.0.1:8000/health` for the JSON liveness response, `http://127.0.0.1:8000/docs` for Swagger, and `http://127.0.0.1:5173` for the shell displaying `backend OK`.

## Verification and known gaps

Setup, five backend tests, the Vite production build, Ruff, and TypeScript checks passed through the portable runner on Windows. The backend tests also passed on Python 3.11.9. The disposable migration tests verified all 10 application tables, preserved data on a second upgrade, and checked SQLite constraints. Live loopback checks returned HTTP 200 from the web page and Swagger, and both the API and its Vite proxy returned `{"status":"ok"}`. The in-app browser could not reach the local preview, so the rendered status remains a manual check. Pytest reports one dependency deprecation warning from Starlette's test client.

## Phase 1 · Synthetic data

`make data-small` generates 6,000 complaints and prints five examples in each of the three languages. `make data` generates 60,000 complaints. Both run offline after the updated `make setup`. Existing workspaces can install the two new Python dependencies with `python scripts/setup_network.py --backend-only`.

Outputs are in `data/raw/small/` and `data/raw/full/`. Each includes complaint and transfer Parquet, a 60-cell GeoJSON, planted scenario and identifier labels, separate duplicate/repeat pairs, the authored hard-set holdout, and a checksum manifest. See the [data card](DATA_CARD.md) and [contracts](CONTRACTS.md#synthetic-corpus).

Use `make test-phase1` to check byte-for-byte rebuilds, small-run timing, language and noise distributions, template splits, holdout separation, planted spans, pair timing, geometry joins, and all planted scenario signals. On hosts without Make, use `python scripts/tasks.py` followed by the same target name.

All 14 Phase 1 checks passed on Python 3.11 and 3.14. The full suite passed with 19 tests, the frontend build, and the existing Starlette dependency warning. Ruff and TypeScript lint checks passed. The measured small and full runs took 0.91 and 14.20 seconds here. All nine full export files matched byte for byte across the Python 3.11 and 3.14 runs.

The data and labels describe the simulator.

## Phase 2 · Text hygiene

Use `backend.nlp.hygiene.prepare_text` before deriving complaint or closure-remark fields. The function returns typed redactions, normalized redacted text, a phonetic key, and a language style. The 27-concept domain lexicon and ITRANS transliteration run offline. See the [text hygiene contract](CONTRACTS.md#text-hygiene).

With the Python environment active, run `python -X utf8 -m backend.nlp.cli analyze "Handpump kharaab hai | phone 0000002345"` from the repository root. From `backend/`, the equivalent module is `nlp.cli`. The CLI uses local rules until `make eval-hygiene` writes a fitted model under `data/processed/phase2/`.

`make test-phase2` passed 46 tests and the full synthetic leak gate. The full suite passed 65 tests and the frontend build. Ruff and TypeScript checks passed. The report and fitted model were byte-identical on Python 3.11 and 3.14. CLI checks covered all four styles and all five redaction tags, including a phone number beside Hindi punctuation.

The full seeded corpus matched all 17,730 planted spans exactly, with 100% precision and recall and zero leaks. The 200-case authored holdout scored 80/80 Hindi, 50/50 English, and 70/70 Hinglish. Mixed-script cases have unit and CLI coverage and no labeled holdout cases. Names outside both contextual rules and the gazetteer can be missed. The Python 3.14 transliteration dependency emits a deprecation warning during tests.

## Phase 3 · Taxonomy and classification

The bilingual taxonomy covers all 21 configured issues. `make models` installs the optional CPU encoder runtime and the pinned MiniLM, multilingual E5 small and base, and LaBSE snapshots. `make eval-nlp` runs offline, fits the character fallback, compares local encoders, and writes the evaluation report and [model card](MODEL_CARD.md). The selected encoder's full-corpus cache is resumable. `make test-phase3` adds focused tests and checks the active classifier against the prototype baseline and the warm latency target.

The CLI uses the fitted classifier from `data/processed/phase3/` and returns `needs review` below 65% confidence. It can use the character classifier when the embedding runtime or selected weights are unavailable. See the [classification contract](CONTRACTS.md#taxonomy-and-classification).

`make test-phase3` passed all 15 focused tests and the full offline evaluation. The regression suite passed 80 tests and the frontend build. Ruff and TypeScript checks passed. The Phase 3 focused tests ran on Python 3.11 and 3.14. The real encoder comparison ran on Python 3.14 and measured all four candidates and all three representations. E5-small was selected from development quality and CPU timings. Its full cache contains 60,000 float32 vectors with 384 dimensions.

The hybrid achieved 1.000 macro-F1 on 9,076 held-out synthetic-template rows and 0.511 on the 200-case authored holdout. Its prototype baseline was 0.733 and 0.467 respectively. On the authored set, abstention was 6.5%, precision among accepted cases was 50.8%, and ECE was 0.441. Warm singleton latency averaged 84.5 ms with a 129.6 ms p95. The first full CPU check took about 95 minutes here. Five CLI examples verified English, Hindi, Hinglish, street lighting, and review when an identifier was the only input. Windows core probing and existing dependencies emit test warnings.

## Phase 4 · Complaint linking, evidence and Lab

`make eval-nlp` builds the local Lab archive and reuses the Phase 3 classifier and compatible complaint vectors. It writes redacted complaint and closure data, scored links, duplicate threads and repeat chains under `data/processed/phase4/`. The [linking report](LINKING_REPORT.md) has held-out pair and history replay metrics, cause span coverage, closure metrics, summaries, and warm latency. `make test-phase4` runs the focused tests and checks the full evaluation.

The Lab analyzer redacts input, classifies the issue, finds earlier complaints and shows cause evidence. An accepted issue and ward allow an advisory thread or repeat suggestion. For historical queries, pass the ward key and a timezone-aware timestamp. See the [Complaint Lab contract](CONTRACTS.md#complaint-linking-evidence-and-lab).

```sh
python -X utf8 -m backend.nlp.cli analyze "Kesarpani mein handpump se paani nahi aa raha hai. Team ke paas spare part hi nahi tha. Phone 0000002345." --location GWALIOR-01 --at 2025-05-20T10:00:00+05:30
```

`make test-phase4` passed all 25 focused tests and the 60,000-complaint evaluation. The focused tests ran on Python 3.11 and 3.14. The full suite passed 105 backend tests and the frontend build. Ruff and TypeScript checks passed.

On 9,076 held-out arrivals, exact prior-incident precision and recall were 8.8% and 15.3% for duplicates and 2.6% and 8.6% for repeats. The simulator randomly chooses from eligible prior tickets and renders complaint text without an asset ID. Treat links as advisory. Cause evidence matched 437 of 444 labeled samples. The archive contained zero surviving values across 17,730 planted identifier spans. The warm Lab averaged 173.4 ms with a 292.8 ms p95.

Speech-to-text is designed, consented-only, not enabled. Summaries use deterministic templates.

## Phase 5 · Analytics and case files

`make eval-analytics` builds severity-ranked case files, likely causes, recommendations, closure scores, trend alerts and themes under `data/processed/phase5/`. It uses the redacted Phase 4 archive and can prepare a missing archive offline. Theme discovery uses the compatible local embedding cache. See the [analytics contract](CONTRACTS.md#analytics-and-case-files) and [evaluation report](ANALYTICS_REPORT.md).

With the backend environment active, print the highest-severity cases and inspect their exact evidence and intervention steps.

```sh
python -X utf8 -m backend.eval.analytics cases --limit 3
python -X utf8 -m backend.eval.analytics themes
```

An operator can save a theme name with `python -X utf8 -m backend.eval.analytics name-theme THEME_ID "Officer label"`. Names are stored separately in local SQLite and are reused on report rebuilds when the theme membership is unchanged.

`make test-phase5` passed 21 focused tests and the full 60,000-complaint evaluation. The focused tests passed on Python 3.11 and 3.14. `make test` passed 126 backend tests and the frontend build. `make lint` passed Ruff and TypeScript checks. The case and theme naming commands were verified on the generated artifact shapes.

The full replay found all eight planted hotspots and ranked all eight causes first. It rejected three of three decoys and flagged all three matched controls, yielding 72.7% hotspot precision. The closure review queue had 99.8% precision and 27.8% recall on simulated unverified closures. The provisional tanker alert fired using two elapsed days and led the monthly baseline by 15 calendar days. The seeded scenarios informed detector development. The case files support review and expose the evidence behind their suggestions.

The separate 6,000-complaint run found six of eight hotspots. It returned a January 3 weekly alert for the tanker case and no monthly alert by the cutoff, so the small run has no measured lead for that case.

## Main dashboard · Step 1 API

`make api` serves the dashboard data at `http://127.0.0.1:8000/docs`. `make demo` starts the API and the existing React shell together. The API runs locally without sign-in. Analytic data comes from cached Phase 5 outputs, and recommendation decisions are stored in the existing SQLite activity log.

See the [API contract](API_CONTRACT.md) for real responses and [the API screenshot](screens/step1/api-docs.png) for the available routes. The published DEMO-LITE site is a separate static snapshot.

Both launch commands served the overview. The tests checked redaction in every route, a decision appearing in the activity log, and the small-cache option. The full regression suite and lint checks passed.

## Main dashboard · Steps 2 and 3

Run `make demo` and open `http://127.0.0.1:5173`. The overview leads with a plain-language finding, then shows how the system works, the leading cases, a ward map, and snapshot counts. The case drawer leads with redacted complaint text before its charts. The other views cover alerts, closure review, impact, the live Complaint Lab, evaluation and saved decisions.

The frontend keeps its service address and the `VITE_STATIC` switch in `frontend/src/api.ts`. A static build uses saved data, including the ranked closure queue and Complaint Lab examples. Live analysis, new decisions and decision history require the local service. Matched-control cases may have no cause phrase to highlight.

See the [Step 2 overview](screens/step2/overview-desktop.png), [Step 3 case file](screens/step3/case-file.png), and [Step 3 activity log](screens/step3/decision-activity.png). The public DEMO-LITE is a separate snapshot.

The live API recheck, full test suite, small-cache checks and lint passed. Browser checks covered the desktop and narrow layouts, live masking and saved decisions. The static build opened without requesting the live API.
