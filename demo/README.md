# Grievance Root-Cause Intelligence Demo

Double-click `index.html` or open it from your browser. All five tabs work offline from that one file. `data.json` is the readable copy of the snapshot embedded in the page.

For a fresh snapshot, run `python -X utf8 scripts/export_demo.py` from the repository root with the backend environment active and the Phase 5 outputs available.

## What the snapshot contains

- **Overview and Case File** show Phase 5 hotspot scores, reported activity, likely-cause factors, redacted evidence, and intervention recommendations. The repeat rate counts distinct corpus reports with recurrence evidence, including observed reopenings and text-corroborated repeat suggestions. Open hotspots had recurrence in the latest corpus week. The awaiting-decision count starts with one leading proposal per case and updates as you act. Decisions stay in the current browser, with in-memory state where file storage is unavailable. Rejecting a recommendation requires a reason.
- **Emerging Alert** shows the simulated tanker schedule issue in Datia. Its provisional weekly signal fired on December 16, 2025, 15 days before the monthly baseline on December 31.
- **Complaint Lab** shows the local pipeline's actual outputs for six authored Hindi, Hinglish, and English samples. Select a sample to inspect redaction, classification confidence, and extracted cause evidence when present. The snapshot contains sanitized text, including the masked example with a fictional name and phone.
- **Impact + Evaluation** derives before-and-after repeat rates for seeded interventions and matched controls from the synthetic corpus manifest counts. It also presents the Phase 5 evaluation metrics.

## Limitations

The complaint records, wards, and intervention histories are synthetic. Phase 5 found eight of eight planted hotspots and also flagged all three matched controls. Closure review achieved 99.8% precision and 27.8% recall against simulated unverified-closure labels. Cause accuracy was measured across eight planted scenarios that informed detector development. Impact figures describe differences in aggregate repeat rates. The Complaint Lab dropdown and evaluation figures are fixed at export time. Findings and recommendations are advisory.

## Submission description

Grievance Root-Cause Intelligence helps district teams investigate recurring public-service complaints in a synthetic MP CM Helpline 181 setting. It surfaces hotspots and likely causes, links each finding to redacted multilingual evidence, and proposes specific interventions for an officer to review. The demo shows an early tanker alert against a monthly baseline, before-and-after repeat rates alongside matched controls, and examples from the real Hindi, Hinglish, and English text pipeline. The entire walkthrough runs offline in a single HTML file.
