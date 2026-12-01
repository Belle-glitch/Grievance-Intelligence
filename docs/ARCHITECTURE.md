# Architecture

Grievance Root-Cause Intelligence is a local, CPU-only demo for identifying recurring service failures in synthetic complaints. It is framed around the MP CM Helpline 181 service context. Demo data and outcomes are synthetic.

## Phase 0 runtime

```mermaid
flowchart LR
    Browser["Browser · React + TypeScript"] -->|"GET /health"| Vite["Vite development server · port 5173"]
    Vite -->|"Same-origin proxy"| API["FastAPI · port 8000"]
    API -->|"200 · status ok"| Vite
    Config["config.yaml"] --> Alembic["Alembic migrations"]
    Alembic --> SQLite[("Local SQLite app state")]
```

The browser shows the API's observed liveness. OpenAPI is available from FastAPI. Database migrations run as a separate command and can create the schema in an empty SQLite file.

## Planned data flow

```mermaid
flowchart TD
    Gen["Phase 1 · Synthetic complaints and planted truth"] --> NLP["Phases 2–4 · Normalize, redact, classify and link complaints"]
    NLP --> Analytics["Phase 5 · Repeat hotspots, likely causes, closure review and alerts"]
    Analytics --> Rank["Rank preventive interventions"]
    Rank --> API["Phase 6 · Role-scoped API"]
    API --> UI["Phases 7–9 · Officer dashboard and evidence"]
    UI -->|"Accept, modify or reject with reasons"| API
    API -->|"Model outputs and human decisions"| Audit[("Audit log")]
    API --> Action["Tracked interventions"]
    Action --> Impact["Repeat rates vs matched control locations"]
    Impact --> Rank
    Gen --> Evaluate["Planted truth and held-out evaluation"]
    NLP --> Evaluate
    Analytics --> Evaluate
    Impact --> Evaluate
    Evaluate --> Report["Phase 10 · Evaluation report and demo"]
```

Parquet will hold generated and analytical tables. SQLite will hold app state, including decisions and action tracking. Complaint text must pass PII redaction before entering app storage or an API response. Findings and closure review concern services and locations. Officers retain decision authority, and impact estimates will report uncertainty against matched controls.
