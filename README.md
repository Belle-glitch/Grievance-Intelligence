# Grievance Intelligence

This dashboard helps a reviewer see which public-service complaints keep coming back. Open a case to read masked complaint excerpts, see what points to a likely cause, and consider a practical next step. The dashboard also shows alerts, closure checks, and how repeat reporting changed after simulated interventions.

All complaint records, places, and intervention histories are synthetic. The categories, evidence highlights, and evaluation results came from the project's own rules and fitted models. They are suggestions for human review.

## Run locally

Use Python 3.11 or newer and Node.js 22.12 or newer. From the repository root:

    make setup
    make models
    make data-small
    make demo

Open [the local dashboard](http://127.0.0.1:5173/). On Windows without Make, run `python scripts/tasks.py` with each target name. See [deployment and local setup details](docs/DEPLOY.md).

The live service masks pasted text and stores recommendation decisions on the local machine. Category prediction requires a fitted classifier. The published snapshot uses saved analytics, case files and Lab examples. It can be reviewed without a server. New analysis and saved decisions require the live service.

## Deploy on Vercel

| Setting | Value |
| --- | --- |
| Root Directory | `frontend` |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Environment variable | `VITE_STATIC=1` |

The saved data files ship under `frontend/public/snapshot`. The static build uses the same synthetic snapshot bundled with the frontend.

**Live deployment** — add the Vercel URL here after deployment.  
[Earlier DEMO-LITE on GitHub Pages](https://belle-glitch.github.io/grievance-dashboard-demo/)

## What to read

- [Demo walkthrough](docs/DEMO_SCRIPT.md)
- [Model card](docs/MODEL_CARD.md)
- [Evaluation results and limits](docs/EVAL_REPORT.md)
- [Eight live Complaint Lab checks](docs/NLP_LAB_CHECK.md)
