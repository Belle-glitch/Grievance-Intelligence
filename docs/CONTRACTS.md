# Contracts

Phase 0 establishes the health endpoint, local runtime connection, SQLite schema and shared configuration. Update this document alongside each later interface change and surface any breaking change in the phase report.

## HTTP

| Request | Response |
| --- | --- |
| `GET /health` | HTTP 200 with JSON `{"status":"ok"}` when the FastAPI process answers. This probes process liveness. |
| `GET /docs` | FastAPI Swagger UI with assets served locally. |
| `GET /openapi.json` | Machine-readable OpenAPI description. |

FastAPI binds to `127.0.0.1:8000` and the Vite development server binds to `127.0.0.1:5173`. The frontend fetches the relative URL `/health`. The Vite development proxy forwards it to FastAPI and the shell displays `backend OK` on the success payload.

## Configuration and migrations

- `config.yaml` is the shared source for the integer `seed`, `districts` list, `date_range.start`, `date_range.end`, and `thresholds`.
- `paths.database`, `paths.raw`, `paths.processed` and `paths.models` are local paths relative to the repository root. Alembic reads `paths.database`, which defaults to `data/state/app.sqlite3`.
- Run `python -m alembic -c backend/alembic.ini upgrade head` from the repository root with the backend environment active. Revision `0001_initial` installs the core schema. Apply subsequent Alembic revisions to evolve it.

## SQLite core schema

| Table | Columns |
| --- | --- |
| `complaints` | `id`, `created_at`, `district`, `block`, `ward_cell`, `dept`, `service`, `issue_type`, `channel`, `lang_style`, `text_redacted`, `status`, `closed_at`, `closure_remark_redacted`, `reopened_flag`, `reopen_count`, `transfer_count`, `thread_id` |
| `threads` | `thread_id`, `kind`, `first_at`, `last_at`, `n_complaints` |
| `hotspots` | `hotspot_id`, `service`, `location_key`, `period`, `repeat_count`, `repeat_rate`, `severity`, `status` |
| `cause_findings` | `finding_id`, `hotspot_id`, `cause_code`, `confidence`, `evidence_json`, `generated_at`, `model_version` |
| `interventions_library` | `code`, `title`, `description`, `cause_codes`, `owner_role`, `effort`, `standard_ref_note` |
| `recommendations` | `rec_id`, `finding_id`, `intervention_code`, `rank_score`, `status`, `decided_by`, `decided_at`, `reason` |
| `actions` | `action_id`, `rec_id`, `started_at`, `due_at`, `closed_at`, `status` |
| `impact_results` | `action_id`, `pre_rate`, `post_rate`, `control_pre`, `control_post`, `did_estimate`, `ci_low`, `ci_high`, `computed_at` |
| `users` | `id`, `name`, `role`, `district_scope`, `dept_scope` |
| `audit_log` | `id`, `ts`, `user_id`, `event`, `object_ref`, `payload_json`, `prev_hash`, `hash` |

`threads.kind` allows `duplicate` or `repeat`. The former denotes another report of the same open incident. The latter denotes a recurrence of the same issue at the same place after closure, including reopens. `recommendations.status` allows `proposed`, `accepted`, `modified` or `rejected`.

IDs are strings except for the integer `audit_log.id`. References between tables use enforced foreign keys. Date-time fields follow the UTC convention. `hotspots.period` is a string label. `evidence_json`, `cause_codes` and `payload_json` use SQLAlchemy JSON. Counts are nonnegative, and repeat rates and finding confidence are in the closed interval from 0 to 1.

Complaint and closure text columns are reserved for redacted text. Phase 1 leaves the app database empty and publishes its synthetic artifacts to the filesystem. Redaction, access scoping, audit behavior and product metric computation arrive in their respective phases.

## Synthetic corpus

`make data-small` writes `data/raw/small/` and `make data` writes `data/raw/full/` under the configured `paths.raw` directory. From an activated backend environment, run `python -X utf8 -m backend.datagen --size small --sample 15` for the corresponding small run. The CLI accepts `--output` and `--config`. Python callers can use `backend.datagen.generate.generate(size, output=None, config_path=...) -> Path`.

| File | Contract |
| --- | --- |
| `complaints.parquet` | One row per complaint, sorted by `created_at`. See field groups below. |
| `transfer_history.parquet` | `complaint_id`, one-based `transfer_index`, `transferred_at`, `from_unit`, `to_unit`, ordered by complaint and event index. |
| `grid_cells.geojson` | RFC-style `FeatureCollection` of synthetic polygons in longitude/latitude degrees. The feature `id` and `properties.ward_cell` match the complaint `ward_cell`. Properties also include `district`, `block`, `block_hi`, and `synthetic`. |
| `ground_truth_hotspots.csv` | `hotspot_id`, `location`, `service`, `true_cause_code`, one-based inclusive `start_week` and `end_week`, `severity`, `intervention_applied_week`, `kind`, `matched_control_location`. `location` and `matched_control_location` use cell IDs. `kind` is `hotspot`, `emerging`, `decoy`, or `control`. |
| `duplicate_pairs.csv` | `complaint_id_a`, `complaint_id_b` in chronological order, `label` (`1` for duplicate, `0` otherwise), and `relation` (`duplicate`, `repeat`, or `independent`). |
| `repeat_pairs.csv` | Same pair columns, with `relation=repeat` and `label=1` for recorded recurrence pairs. |
| `planted_pii.csv` | `complaint_id`, `pii_type`, `value`, `start_offset`, `end_offset`. Offsets are zero-based Unicode code points with an exclusive end in `text_raw`. |
| `hard_set.csv` | Byte copy of the separately authored `data/fixtures/hard_set.csv`. Columns `id`, `lang_style`, `dept`, `service`, `issue_type`, `text_raw`. Every row is test-only. |
| `manifest.json` | Schema version, enabled synthetic flag, build settings, measured counts, treatment/control denominators and repeat counts, and SHA-256 of the other files. Published last. Verify hashes when consuming a refreshed export. |

CSV files use UTF-8, a header, and empty fields for nulls. Parquet timestamps are millisecond UTC values. The generator schedules and observes lifecycle events in Indian Standard Time, and `week` counts seven-day intervals from `date_range.start` through week 52. `initial`, `duplicate`, and `repeat` identify ticket relations. A duplicate shares `incident_id` with its parent. A repeat inherits the same `asset_id` from a closed parent but has a new `incident_id`. Positive pair endpoints, `prior_complaint_id`, and transfer history use complaint `id`.

| Complaint field group | Columns |
| --- | --- |
| Request | `id`, `created_at`, `district`, `block`, `ward_cell`, `location_key`, `dept`, `service`, `issue_type`, `channel`, `lang_style`, `text_raw`, `week`. `location_key` equals `ward_cell`. |
| Text evaluation | `template_id`, `split` (`train`, `dev`, `test`), `noise_types` (empty list for clean text), `has_planted_pii`. |
| Lifecycle | `assigned_at`, `first_response_at`, `status`, `first_closed_at`, `closed_at`, `closure_remark_raw`, `closure_quality`, `reopened_at`, `reopened_flag`, `reopen_count`, `transfer_count`. `first_closed_at` preserves the original closure. `closed_at` records the current effective closure and is null during an open or reopened state. |
| Simulation truth | `asset_id`, `incident_id`, `report_kind`, `prior_complaint_id`, `hotspot_id` for the active scenario, including a control or decoy when applicable. |

Use the raw text and planted identifier files only for local synthetic-data work. Later production-path analysis consumes redacted text. Reserve simulation truth, gold issue labels, hard-set labels, and closure-quality labels for supervision or evaluation. Preserve template splits in evaluation joins.

## Text hygiene

`backend.nlp.hygiene.prepare_text(text, model=None) -> PreparedText` runs redaction before generating `normalized_text`, `phonetic_key`, or `language_style`. It returns those fields, `redacted_text`, and the matching `redaction_spans`. Reuse this boundary for complaint and closure-remark text before writing application data. Persist and serve its redacted fields only.

| Python interface | Result |
| --- | --- |
| `backend.nlp.redact.redact_text(text)` | `RedactionResult(text, spans)`. Each span has `start`, `end`, and `kind`. Offsets refer to the original Unicode code points, with an exclusive end. Spans contain no identifier value. |
| `backend.nlp.normalize.normalize_text(text)` | Normalized display text. Call `prepare_text` for input that may contain identifiers. |
| `backend.nlp.normalize.phonetic_key(text)` | A consonant-oriented key using Devanagari transliteration and folded Hindi spelling variants. |
| `backend.nlp.normalize.canonical_concepts(text)` | Canonical domain concept IDs in first-match order. |
| `backend.nlp.language.detect_language(text, model=None)` | `hi`, `en`, `hinglish`, or `mixed`. Pass sanitized text. Rules and lexicon cues provide a fallback before model fitting. |

Redaction kinds are `PHONE`, `ID_NUMBER` (including PAN), `PERSON`, `EMAIL`, and `ADDRESS_NO`. The redacted strings contain typed tags such as `[PHONE]`. The local CLI displays redacted text, normalized redacted text, phonetic key, and language style.

`make eval-hygiene` reads the synthetic Phase 1 corpus and writes `hygiene_report.json` and the fitted `language_model.json` under `paths.processed/phase2`. The classifier uses redacted English and Hinglish rows from the Phase 1 `train` split. Script rules handle Hindi and mixed-script text. The separate authored holdout is evaluated after fitting. Exact span and kind matches determine precision and recall. The build also checks every planted span for coverage and residual identifiers. A failed gate returns a nonzero status and lists misses by complaint ID, type, and offsets. Report files exclude raw grievance text and identifier values.

## Taxonomy and classification

`backend.nlp.taxonomy.load_taxonomy()` maps stable `department/service/issue_type` IDs to immutable leaves. Each leaf supplies its path and authored prototypes. The YAML contains Hindi and English labels, descriptions, and examples for departments, services, and issues. IDs match the Phase 1 `dept`, `service`, and `issue_type` columns.

`backend.nlp.prediction.predict_taxonomy(prepared, directory=None)` accepts the redaction-first `PreparedText` and returns a `Classification` when a model is fitted. `top_label` preserves the highest-scoring class, `confidence` is its calibrated probability, and `label` is null when the result needs review. The CLI displays only `label` as a decision. Without a fitted model or phonetic tokens, it displays `needs review`.

`make models` is the networked CPU runtime and weight setup. Model IDs and revisions are pinned in `backend.nlp.embeddings.MODEL_SPECS`. `make eval-nlp` then runs with local files only. Text vectors are L2-normalized float32 and saved as `.npy` under `paths.processed/phase3/vectors`. Cache keys include the model revision, encoder settings, and a digest of the ordered sanitized text.

The evaluation writes `classification_report.json`, `selection.json`, and locally fitted joblib models under `paths.processed/phase3`. The fallback file is `char-ngram.joblib`. An active hybrid uses `hybrid-<encoder>-<revision prefix>.joblib` and the encoder alias in `selection.json`. Use these joblib files only from the local fitting command. If local weights become unavailable, prediction uses the character classifier. The report's `corpus_vector_cache` is the selected encoder's full vector array in Phase 1 complaint row order when it was produced. The JSON report includes matrices, per-style metrics, coverage, ECE, and observed latency. Generated artifacts contain no original complaint text.

## Complaint linking, evidence and Lab

`backend.nlp.threads.PairMatcher` uses service, ward cell or block, and configurable temporal windows. When both tickets have confident text-derived issue predictions, they must agree. A duplicate arrives before the earlier ticket's first closure. A repeat arrives after an effective closure at the same service and place. A ticket's own reopening is a recurrence event. Offline linking keeps one best eligible prior link per later complaint. Labeled development pairs fit the pair cutoffs. A development-only replay with unlinked cases can raise the archive cutoffs. The report presents held-out labeled-pair scores and full test-arrival replay scores separately. The replay counts a match when both the relation and prior incident agree with planted truth.

`backend.nlp.pipeline.analyze_complaint(text, *, index=None, model=None, location_key=None, created_at=None, limit=5)` returns a `ComplaintAnalysis` with prepared text and typed redaction offsets, taxonomy prediction and confidence, nearest past complaints, an optional advisory link, cause evidence and history status. With the default index it uses the local archive. Supply an ISO 8601 timezone on explicit times. The default time is one second after the last archived arrival. Linking requires both a ward cell and an accepted service prediction. If the text supplies a known ward key, the pipeline can use it directly. A candidate hotspot key is `service/location_key`.

`backend.nlp.evidence.extract_cause_evidence(text, closure_remark=None)` takes redacted strings and returns lexical or prototype-backed cause spans. Each span records its source and half-open Unicode code-point offsets in that source. `SummaryFacts` and `summarize_evidence` produce the supported counts and time windows. `summary_is_grounded` checks the numbers in the rendered text. `backend.nlp.closure.analyze_closures` accepts aligned redacted complaint and remark rows and computes cluster IDs, generic tone flags, concrete action spans, and semantic or phonetic similarity.

| Output under `paths.processed/phase4` | Contents |
| --- | --- |
| `archive.parquet` | Redacted complaint text, phonetic key, complaint ID, service and geography, optional predicted issue hint, lifecycle times as UTC epoch milliseconds, and duplicate or repeat group IDs. |
| `archive_chars.npz`, `index.json` | Row-aligned hashed character features, checked archive hashes, windows, fitted thresholds and the optional verified Phase 3 vector reference. |
| `links.parquet`, `threads.json`, `repeat_chains.json` | Selected prior/later links and score components, duplicate groups, and ordered repeat chains with ISO UTC times and inter-arrival and closure-gap hours. |
| `closures.parquet` | Complaint ID, redacted remark, boilerplate cluster, generic and action flags, action offsets and similarity method and value. |
| `linking_report.json` | Held-out pair and archive replay metrics, evidence and closure measurements, grounded summaries, archive leak check and warm Lab timings. |

`make eval-nlp` reuses existing Phase 3 artifacts and writes the Phase 4 outputs and the measured linking report. A fresh checkout can fit the earlier models through the same target. Phase 4 verifies that the Phase 3 embedding key matches the exact ordered redacted inputs. Character features support linking and retrieval when encoder weights or aligned vectors are absent. The live pipeline shares one query encoding when the classifier and archive use the same model.

## Analytics and case files

`make eval-analytics` reads the matching synthetic corpus and redacted Phase 4 archive. `make test-phase5` runs the analytics tests and full evaluation. Run `python -X utf8 -m backend.eval.analytics cases --limit 3` with the backend environment active to print the top three case files in severity order. Use `python -X utf8 -m backend.eval.analytics name-theme THEME_ID "Officer label"` with a discovered theme ID to save a local officer label.

`backend.analytics.history.load_history(corpus, archive)` joins the redacted archive to operational fields by complaint ID and verifies the archived row order. Operational time fields use UTC epoch milliseconds. The recurrence indicator counts each complaint once when it has an observed reopening or a Phase 4 repeat suggestion with strong character similarity, a high overall score, and an eligible post-closure time gap. Planted incidents, assets, scenario IDs and outcomes stay in the evaluation boundary.

`backend.analytics.hotspots.detect_hotspots` returns the highest-severity qualifying period for each service and ward. The detector uses sustained recurrence, peer medians and a median absolute deviation scale. Its pressure measure combines repeat, reopen, and escalation rates. Severity exposes weighted contributions from repeat count and rate, reopen rate, affected wards, duration, and peer gap. Hotspot periods are retrospective and use reopen events observed through the corpus cutoff.

`backend.analytics.causes.build_evidence_bundle` uses scoped redacted rows and their service and district peers. `rank_causes` returns two likely causes by default. Each finding includes its raw score, calibrated confidence, observed and reference values, normalized and weighted factors, and evidence that would lower the finding. Text examples include the complaint ID, redacted source string and half-open Unicode offsets. Cause probabilities use temperature scaling and temper confidence on sparse or weak evidence.

`backend.analytics.closure_queue.score_closures` uses five weighted components on a 0–100 scale. Each score records its peer closure time reference and any observed days to reopen or to a sufficiently similar later report. The summary derives counts and rates by service and ward. These flags support case review.

`backend.analytics.trends.detect_alerts` evaluates weekly counts by service and location cluster, using the ward when no wider cluster is supplied. A provisional signal uses only week-to-date counts and a higher count threshold. Each alert records observed and expected counts, the EWMA level and upper limit, the dispersion-aware count z-score, severity, elapsed days, period status, and the signal date. `monthly_baseline` evaluates completed calendar month-end reports on the same count signals. Detection dates use Indian Standard Time.

`backend.analytics.themes.discover_themes` clusters unexplained recent complaints by service with HDBSCAN on the aligned complaint vectors. Keywords come from class-based TF-IDF on redacted text. Theme counts refer to the sampled rows and each ID remains stable for identical membership. Officer names are stored locally by theme ID. A run without aligned embedding vectors publishes no discovered themes.

`backend.analytics.interventions.rank_interventions` uses the local YAML library. Each recommendation records the matched cause, confidence, hotspot severity, effort-based feasibility, and their product. Steps, owner role, effort, success indicator and the note `verify against department service standards` travel with the recommendation.

| Output under `paths.processed/phase5` | Contents |
| --- | --- |
| `case_files.json` | Severity-ranked hotspot windows with grounded summaries, likely causes, exact redacted examples, and recommendations. |
| `alerts.json` | `weekly` alerts and `monthly_baseline` alerts. |
| `closure_queue.parquet` | Closure review score and its components per complaint. |
| `closure_summary.json` | Review counts, rates and average scores by service and location. |
| `themes.json` | Service-level theme labels, keywords, member complaint IDs, window and sample counts, and available officer names. |
| `analytics_report.json` | Synthetic hotspot and decoy metrics, cause ranking and calibration, closure review measures, and weekly versus monthly detection time. |
