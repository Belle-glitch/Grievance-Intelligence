<div align="center">

# Grievance Intelligence

**Find out why the same complaints keep coming back, and what would stop them.**

Root-cause analytics for public-service grievances, built around a CM Helpline 181 style water-supply scenario.

![Data: synthetic](https://img.shields.io/badge/data-100%25%20synthetic-8a6d3b)
![Advisory only](https://img.shields.io/badge/decisions-advisory%20only-2f6f4e)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![Node 22.12+](https://img.shields.io/badge/node-22.12%2B-5fa04e)
![React + Vite](https://img.shields.io/badge/frontend-React%20%2B%20Vite-646cff)
![Languages](https://img.shields.io/badge/languages-Hindi%20%7C%20Hinglish%20%7C%20English-c0392b)

[Live demo (static)](https://belle-glitch.github.io/grievance-dashboard-demo/) ·
[Demo walkthrough](docs/DEMO_SCRIPT.md) ·
[Evaluation](docs/EVAL_REPORT.md) ·
[Model card](docs/MODEL_CARD.md)

<br>

![Dashboard tour: overview, emerging alerts, closure review, impact, Complaint Lab and evaluation](docs/media/dashboard-tour.gif)

</div>

> **Every complaint, place and outcome in this repository is synthetic.** Categories, evidence
> highlights and evaluation results come from the project's own rules and fitted models. They are
> suggestions for a human reviewer, never automated decisions.

---

## Why this exists

Helplines measure how fast a ticket is closed. A handpump can be "resolved" five times in a month and
still be broken. Grievance Intelligence looks across tickets instead of at one ticket: it links repeat
reports from the same place, finds the places where problems keep returning, explains the likely cause
with highlighted evidence, suggests a practical fix, and then checks whether repeats actually fell
against a similar place where no action was taken.

## How it works

```mermaid
flowchart LR
    A["Complaints<br/>Hindi · Hinglish · English"] --> B["Clean & mask<br/>identifiers"]
    B --> C["Classify issue<br/>and language"]
    C --> D["Link duplicates<br/>and repeats"]
    D --> E["Find hotspots<br/>vs similar places"]
    E --> F["Explain likely cause<br/>with evidence"]
    F --> G["Suggest a fix"]
    G --> H["Officer decides"]
    H --> I["Measure impact<br/>vs matched control"]
```

| Step | What happens |
| --- | --- |
| **Clean and mask** | Normalises messy text (spelling variants, Devanagari digits, ALL-CAPS) and replaces names, phone numbers and ID numbers with tags such as `[PERSON]` and `[PHONE]` before anything else reads it. |
| **Classify** | Detects the language style and predicts the issue type. Unsure cases go to review instead of getting a forced label. |
| **Link** | Separates *duplicates* (the same incident reported again while open) from *repeats* (the problem returning after closure). |
| **Find hotspots** | Compares each place with similar places in its district, so naturally busy areas are not flagged just for being busy. |
| **Explain** | Scores likely causes (spare-part shortage, temporary fixes, bounced complaints and more) and shows the phrases that point to them. |
| **Act and measure** | Ranks preventive actions, records the officer's decision, and compares repeat rates before and after against a matched control. |

## A tour of the dashboard

### Case file: from complaints to a likely cause

Masked complaint excerpts with the clue words highlighted, the week-by-week pattern of reports,
closures and reopenings, and why each cause was suggested.

![Case file for a handpump hotspot, scrolling through evidence, weekly pattern and likely causes](docs/media/case-file.gif)

### Complaint Lab: one complaint, any language

The same pipeline on Hindi, Hinglish and English reports: language, issue category, masked
identifiers and the cause evidence it found.

![Complaint Lab cycling through Hindi, Hinglish and English examples](docs/media/complaint-lab.gif)

### Early warning before the monthly report

Weekly counts with a smoothed baseline and a warning limit, compared with what a monthly report
would have shown.

![Emerging alerts: a tanker spike flagged by the weekly warning before the monthly report](docs/media/alerts.png)

### Closure review and impact

<table>
<tr>
<td width="50%"><img src="docs/media/closure-review.png" alt="Closure review queue ranked by place and service"></td>
<td width="50%"><img src="docs/media/impact.png" alt="Impact: repeat rate before and after an action, compared with a matched control where no action was taken"></td>
</tr>
<tr>
<td><b>Closure review.</b> Closures that look too quick, too generic or that drew a fresh complaint, ranked by place and service. Places are reviewed, never individual officers.</td>
<td><b>Impact.</b> Repeat rates before and after an action, set against a similar place where no action was taken.</td>
</tr>
</table>

### Evaluation, in the open

![Evaluation page with language results and limitations](docs/media/evaluation.png)

## Results at a glance

From the saved evaluation on synthetic data ([full report](docs/EVAL_REPORT.md)):

| Check | Result |
| --- | --- |
| Hotspots | Found **all 8** planted hotspots; the planted cause ranked **first in all 8**. Three extra places flagged were the matched controls. |
| Early warning | The tanker signal arrived **15 days before** the monthly baseline in this simulation. |
| Identifier masking | **Zero** surviving planted identifier values across 17,730 spans. |
| Cause evidence | Matched the planted cause in **437 of 444** sampled held-out complaints. |
| Language and category (hand-written holdout) | Correct category for 36 of 80 Hindi, 35 of 70 Hinglish and 24 of 50 English cases (cases sent for review count as misses). |
| Repeat linking | Replaying history, 8.8% of proposed duplicate links and 2.6% of proposed repeat links pointed to the correct prior incident: complaint text rarely names the exact asset. |

These numbers describe a simulation and cannot establish the effect of a real intervention.

## Guardrails

- **Advisory only.** The system suggests; an officer decides whether to act.
- **Privacy first.** Identifiers are masked at ingest; only masked text is shown or stored.
- **Places, not people.** Analysis ranks places and services, never individual officers.
- **Honest numbers.** Every figure on screen is computed from data, and the evaluation page shows the weak spots.

## Quick start

Requires Python 3.11+ and Node.js 22.12+. From the repository root:

```sh
make setup
make models
make data-small
make demo
```

Then open <http://127.0.0.1:5173/>. On Windows without Make, run `python scripts/tasks.py <target>`
for each step. To regenerate the fitted models and analytics, run `make eval-hygiene`,
`make eval-nlp` and `make eval-analytics`, then restart the demo. See [docs/DEPLOY.md](docs/DEPLOY.md).

The live service analyses new text and records decisions on the local machine. The static build
below uses saved analytics, case files and Complaint Lab examples, and needs no server.

<details>
<summary><b>Deploy the static dashboard on Vercel</b></summary>

| Setting | Value |
| --- | --- |
| Root Directory | `frontend` |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Environment variable | `VITE_STATIC=1` |

The saved data ships under `frontend/public/snapshot`.

</details>

## Repository layout

```text
backend/
  nlp/          text cleaning, masking, language, classification, linking, cause evidence, Complaint Lab
  analytics/    hotspots, likely causes, closure review, trend alerts, themes, interventions
  datagen/      synthetic complaints with planted ground truth
  eval/         evaluation harnesses
  app/          API service
  tests/
frontend/       React + Vite dashboard (live and static modes)
demo/           standalone static demo page
docs/           model card, evaluation, data card, demo script, decisions
scripts/        task runner and demo export
```

## Documentation

| Document | What is in it |
| --- | --- |
| [Demo walkthrough](docs/DEMO_SCRIPT.md) | A short guided tour of every screen |
| [Model card](docs/MODEL_CARD.md) | Models, intended use and limits |
| [Evaluation report](docs/EVAL_REPORT.md) | Results with denominators and caveats |
| [Linking report](docs/LINKING_REPORT.md) | Duplicate and repeat linking in detail |
| [Complaint Lab checks](docs/NLP_LAB_CHECK.md) | Eight live checks of the pipeline |
| [Data card](docs/DATA_CARD.md) | How the synthetic data was generated |
| [Decisions](docs/DECISIONS.md) | Design choices and why |

## Limitations

- All data is synthetic; real complaints will be messier.
- Classification on the hand-written holdout is far weaker than on generated text (about half correct per language).
- Complaint text rarely identifies the exact handpump or pipe, so repeat links are often wrong at the asset level.
- Most closure-review flags are accurate, but many unverified closures are missed.
- Impact figures describe a simulation and do not prove the effect of a real intervention.
