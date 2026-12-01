import { useEffect, useState } from "react";
import { api, staticMode, type Filters, type HotspotsData, type OverviewData } from "./api";
import { CasePanel } from "./CasePanel";
import { Drawer } from "./Drawer";
import { Overview } from "./Overview";
import { AlertsView, EvaluationView, ImpactView } from "./SignalsViews";
import { ActivityPanel, ClosureView, LabView } from "./WorkViews";

const emptyFilters: Filters = { district: "", service: "" };
const views = [
  { id: "overview", label: "Overview" },
  { id: "alerts", label: "Emerging alerts" },
  { id: "closures", label: "Closure review" },
  { id: "impact", label: "Impact" },
  { id: "lab", label: "Complaint Lab" },
  { id: "evaluation", label: "Evaluation" },
] as const;
type View = typeof views[number]["id"];

function serviceLabel(value: string) {
  return value.replaceAll("_", " ").replace(/^./, letter => letter.toUpperCase());
}

export function App() {
  const [filters, setFilters] = useState(emptyFilters);
  const [overview, setOverview] = useState<OverviewData>();
  const [hotspots, setHotspots] = useState<HotspotsData>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [selectedCase, setSelectedCase] = useState("");
  const [view, setView] = useState<View>("overview");
  const [showActivity, setShowActivity] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([api.overview(controller.signal), api.hotspots(filters, controller.signal)])
      .then(([newOverview, newHotspots]) => {
        if (controller.signal.aborted) return;
        setOverview(newOverview);
        setHotspots(newHotspots);
        setError("");
      })
      .catch(() => {
        if (!controller.signal.aborted) setError("The dashboard data could not be loaded.");
      });
    return () => controller.abort();
  }, [filters, attempt]);

  const filtered = Boolean(filters.district || filters.service);

  function openView(next: View) {
    setView(next);
    window.scrollTo(0, 0);
  }

  return (
    <div className="dashboard" data-view={view}>
      <a className="skip-link" href="#dashboard-content">Skip to content</a>
      <header className="app-header">
        <div className="shell-width header-row">
          <div className="identity">
            <p className="app-name">Grievance intelligence</p>
            <div className="app-context">
              <span className="data-chip">Synthetic demo data</span>
              <span className="advisory">Advisory only. A human decides.</span>
              {staticMode && <span className="snapshot-label">Saved snapshot</span>}
            </div>
          </div>
          <div className="header-controls">
            {view === "overview" && <div className="filters" aria-label="Overview filters">
              <label>District
                <select value={filters.district} onChange={event => setFilters(current => ({ ...current, district: event.target.value }))}>
                  <option value="">All districts</option>
                  {hotspots?.districts.map(district => <option key={district}>{district}</option>)}
                </select>
              </label>
              <label>Service
                <select value={filters.service} onChange={event => setFilters(current => ({ ...current, service: event.target.value }))}>
                  <option value="">All services</option>
                  {hotspots?.services.map(service => <option value={service} key={service}>{serviceLabel(service)}</option>)}
                </select>
              </label>
            </div>}
            <button className="button secondary activity-launch" type="button" onClick={() => setShowActivity(true)}>Activity</button>
          </div>
        </div>
        <nav className="shell-width nav-row" aria-label="Dashboard views">
          {views.map(item => <button key={item.id} type="button"
            className={`view-link${item.id === view ? " current" : ""}`}
            aria-current={item.id === view ? "page" : undefined}
            onClick={() => openView(item.id)}>{item.label}</button>)}
        </nav>
      </header>
      <main id="dashboard-content" className="shell-width page">
        {view === "overview" && <>
          {error && <div role="alert" className="state-panel">
            <p>{error}</p><button className="button secondary" type="button" onClick={() => { setError(""); setAttempt(value => value + 1); }}>Retry</button>
          </div>}
          {!overview || !hotspots ? (!error && <p role="status" className="state-panel">Loading the overview…</p>) : (
            <Overview overview={overview} hotspots={hotspots} filtered={filtered} onOpenCase={setSelectedCase} />
          )}
        </>}
        {view === "alerts" && <AlertsView />}
        {view === "closures" && <ClosureView />}
        {view === "impact" && <ImpactView />}
        {view === "lab" && <LabView />}
        {view === "evaluation" && <EvaluationView />}
      </main>
      {selectedCase && <Drawer title="Case file" onClose={() => setSelectedCase("")}>
        <CasePanel id={selectedCase} onDecision={() => setAttempt(value => value + 1)} />
      </Drawer>}
      {showActivity && <Drawer title="Activity" compact onClose={() => setShowActivity(false)}>
        <ActivityPanel />
      </Drawer>}
    </div>
  );
}
