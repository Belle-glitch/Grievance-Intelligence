# Decisions

## Phase 0

- Interpret the user's “read and begin” request as starting Phase 0, then pause for review.
- Use Alembic revisions to evolve the SQLite schema and a file path from the root configuration for local app state.
- Use Vite's same-origin `/health` proxy on loopback for the development shell.
- Keep API liveness independent of data generation and SQLite state so either can be diagnosed independently.
- Serve Swagger UI assets from the local backend for offline use.
- Put dependency installation behind `make setup` and offer a Python entry point for Windows shells without Make.
- Use seed `181` and a 52-week synthetic date range starting Monday, 6 January 2025. Thresholds are provisional configuration for later phases.

## Phase 1

- Use separate `small` and `full` export directories, size-prefixed complaint IDs, and a reproducible checksum manifest.
- Use PyArrow for schema-controlled Parquet and bundle the Python timezone data dependency for portable UTC readers.
- Add street lighting under the municipal-services catalog while keeping the planted causes and hard set focused on water services.
- Use fictional zero-prefixed phones and identification numbers, fictional names, and `example.invalid` email addresses in the identifier truth fixture.
- Hold out complete template IDs within each language and template class. Store the independently authored prompt set as a static fixture with author-provided labels.
- Use cell plus service for scenario placement, encode operational events through the dataset cutoff, and assign duplicate and repeat links using chronology and incident identity.

## Phase 2

- Redact at the preparation boundary before producing normalized text, phonetic keys, or classification inputs. Keep only identifier kinds and original-text coordinates in redaction metadata.
- Use local ITRANS transliteration and explicit spelling equivalences for the approximate consonant key. Keep the normalized display text in its original script.
- Combine Unicode script ratios, lexicon cues, and character n-gram weights fitted from redacted Phase 1 training rows. Use script and lexicon rules when the fitted model is absent.
- Measure exact typed span precision and recall on the full synthetic corpus. Fail independently on any surviving planted identifier value or unmasked span.

## Phase 3

- Use stable slash-separated taxonomy IDs and bilingual prototypes authored from issue definitions. Keep the authored holdout separate from model fitting, selection, and calibration.
- Compare all candidates on a common stratified sample of reports, duplicate pairs, and planted causes. Rank mean development duplicate F1, probe accuracy, and cause purity among candidates with warm CPU latency below 100 ms. Report quality separately on test templates.
- Compare char n-gram, embedding-only, and hybrid representations on a shared stratified split. Fit the character fallback on the full corpus and cache full-corpus vectors for the selected interactive encoder.
- Inject seeded label flips only into supervised training labels. Fit temperature on clean development templates and use the configured confidence threshold for abstention.

## Phase 4

- Use one best eligible earlier link per incoming report. Block by service and the most specific available historical location. Preserve first closure and reopening times when classifying the relation.
- Fit independent character and hybrid link thresholds on development-template pairs. Tighten archive cutoffs with a replay that includes unlinked development arrivals and excludes held-out outcomes from fitting. Reuse the Phase 3 vector archive only when its ordered input digest matches.
- Gate incompatible issue types only when both issue predictions are accepted. Use the fitted Phase 3 classifier for historical hints and reserve planted incident IDs for evaluation.
- Use explicit or recognized ward IDs for suggestions. Default the Lab clock to just after the last simulated report so the fixture can be replayed.
- Use one CPU thread for live query encoding. Local profiling showed lower singleton latency while the batch encoder benefits from its existing thread budget.
- Report cause cues with sanitized source offsets and render summaries from measured counts. Use location and service keys for candidate hotspots ahead of Phase 5 scoring.
- Speech-to-text is designed, consented-only, not enabled.

## Phase 5

- Measure recurrence with observed reopenings and strongly corroborated Phase 4 repeat suggestions. The Phase 4 replay showed weak precision on exact prior incidents.
- Detect recurring conditions with rolling geographic windows and robust district service peers. Use wider service peers for districts with sparse comparison wards. Repeated appearance over at least two weeks reduces the influence of one-off volume spikes.
- Preserve a factor breakdown for all likely causes and retain a bounded sample of exact spans from redacted complaint text and closure remarks. Use leave-one-location-out confidence calibration for synthetic evaluation. Fit the published temperature after evaluation using the available eligible scenarios.
- Compare calendar-month reports with weekly signals. Allow an earlier provisional weekly signal after two elapsed days when the week-to-date count clears a stricter threshold. Report lead in elapsed days and leave it undefined when the baseline has no alert by the cutoff.
- Use HDBSCAN and class-based TF-IDF with the Phase 3 vectors that align to the complaint archive. Store officer-assigned theme names by membership-derived ID in local SQLite.
- Keep closure summaries at the service and ward level. Rank interventions by cause confidence, hotspot severity and effort-based feasibility, with a note to verify department standards.
