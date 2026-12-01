# Phase plan

Check off a phase when its exit checks pass and the implementation is reported for review.

- [x] **Phase 0 · Foundation.** Scaffold, shared configuration, health endpoint and React shell, initial SQLite migration, and handoff documentation. Verify setup, tests and frontend build.
- [x] **Phase 1 · Synthetic data.** Seeded multilingual complaints, planted causes and decoys, duplicate truth, a separate hard set, local GeoJSON and a data card. Verify reproducibility, planted patterns and small-run timing.
- [x] **Phase 2 · Text hygiene.** Normalization, domain lexicon, phonetic keys, language style and typed PII redaction. Measure hard-set accuracy and redaction against planted PII with a leak test.
- [x] **Phase 3 · Classification.** Compare embeddings, fuse with character n-grams, build bilingual taxonomy, and calibrate classification with abstention. Report metrics by language style, ablation, calibration and latency.
- [x] **Phase 4 · Threads and evidence.** Distinguish open-incident duplicates from post-closure repeats, extract highlighted evidence, analyze closure remarks and deliver the Complaint Lab pipeline. Evaluate linking, evidence, grounding and latency.
- [x] **Phase 5 · Analytics.** Detect hotspots, likely causes, closure review and emerging alerts. Rank interventions and compare computed results against planted truth and the monthly baseline.
- [ ] **Phase 6 · Backend and impact.** Publish typed role-scoped endpoints, record decisions and model outputs in an audit log, track intervention actions and estimate impact against matched controls. Test access isolation, PII and audit behavior.
- [ ] **Phase 7 · Design system and overview.** Add the app shell, role login, design tokens, local fonts, accessible themes and live overview. Run role smoke tests, design lint and screenshot checks.
- [ ] **Phase 8 · Map and case file.** Show local GeoJSON hotspots and an evidence-rich case file with real officer decision actions. Verify map-to-decision flow and the auditor view.
- [ ] **Phase 9 · Remaining views.** Connect closure review, alerts, impact, Complaint Lab, audit and evaluation. Verify live data, roles, accessibility and design constraints.
- [ ] **Phase 10 · Evaluation and delivery.** Generate the evaluation report and model card, prepare the offline demo and walkthrough, then verify the end-to-end deliverable.
