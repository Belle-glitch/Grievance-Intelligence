# Deployment

Import the project Git repository into Vercel and use these settings for the static dashboard.

| Setting | Value |
| --- | --- |
| Root Directory | `frontend` |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Environment Variable | `VITE_STATIC=1` |

The frontend bundles saved data from within its own source directory. These settings build the dashboard without a backend service.

Vite copies the public JSON files from `frontend/public/snapshot` to `dist/snapshot`. The screens in static mode bundle the matching saved data. Check Overview, a hotspot case file, Alerts, Closure review, Impact, Evaluation, and a saved Complaint Lab example on the deployment preview. Activity shows that saved decisions require the live service.

## Build and preview locally

From the repository root in PowerShell:

```powershell
Set-Location frontend
npm ci
$env:VITE_STATIC = "1"
npm run build
npm run preview
```

## Run with the live service

Open a fresh shell in the repository root and run:

```sh
make setup
make models
make data-small
make demo
```

Open the [local dashboard](http://127.0.0.1:5173). Model download and synthetic data generation prepare local inputs. To regenerate the full fitted models and analytic results, run `make eval-hygiene`, `make eval-nlp`, and `make eval-analytics`, then restart the demo.

The earlier static version remains available as a [GitHub Pages demo](https://belle-glitch.github.io/grievance-dashboard-demo/).

