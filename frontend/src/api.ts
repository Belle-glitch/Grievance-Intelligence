/** The dashboard's connection to the local service or to the bundled snapshot. */

export interface Filters { district: string; service: string }

export interface SnapshotInfo {
  start_date: string;
  end_date: string;
  complaints: number;
  model_version: string;
  synthetic: boolean;
}

export interface Hotspot {
  id: string;
  district: string;
  block: string;
  service: string;
  location_key: string;
  complaint_count: number;
  reopen_count: number;
  repeat_count: number;
  repeat_rate: number;
  severity: number;
  start_week: number;
  end_week: number;
}

export interface HotspotSummary extends Hotspot { likely_cause: string; headline: string }

export interface OverviewData {
  headline: string;
  counts: {
    complaints: number;
    recurrence_reports: number;
    repeat_rate: number | null;
    hotspots: number;
    open_hotspots: number;
    emerging_alerts: number;
    recommendations_awaiting: number;
  };
  top_hotspots: HotspotSummary[];
  snapshot: SnapshotInfo;
}

export type Position = [number, number];
export type Geometry =
  | { type: "Polygon"; coordinates: Position[][] }
  | { type: "MultiPolygon"; coordinates: Position[][][] };

export interface HotspotFeature {
  type: "Feature";
  id: string;
  geometry: Geometry;
  properties: Pick<HotspotSummary, "location_key" | "district" | "service" | "severity" | "likely_cause"> & {
    hotspot_id: string;
  };
}

export interface HotspotsData {
  hotspots: HotspotSummary[];
  geojson: { type: "FeatureCollection"; features: HotspotFeature[] };
  districts: string[];
  services: string[];
}

export interface EvidenceSpan {
  source: "complaint" | "closure_remark";
  start: number;
  end: number;
  text: string;
  match_type: string;
}

export interface ComplaintExample {
  complaint_id: string;
  source_text: string;
  spans: EvidenceSpan[];
}

export interface CauseFactor {
  name: string;
  normalized: number;
  observed: number | null;
  reference: number | null;
  weight: number;
  contribution: number;
}

export interface CauseFinding {
  cause_code: string;
  label: string;
  confidence: number;
  score: number;
  factors: CauseFactor[];
  what_would_change: string;
}

export type Decision = "accept" | "modify" | "reject";
export interface DecisionInput { decision: Decision; reason?: string; modification?: string }
export interface DecisionEntry {
  id: number;
  timestamp: string;
  recommendation_id: string;
  decision: Decision;
  reason: string | null;
  modification: string | null;
}

export interface Recommendation {
  id: string;
  status: "proposed" | "accepted" | "modified" | "rejected";
  decision: DecisionEntry | null;
  intervention: {
    code: string;
    title: string;
    steps: string[];
    effort: string;
    owner_role: string;
    success_indicator: string;
    standard_ref_note: string;
  };
}

export interface CaseData {
  hotspot: Hotspot;
  timeline: { week: number; complaints: number; closures: number; reopens: number }[];
  likely_causes: CauseFinding[];
  evidence: {
    cause_text: Record<string, {
      examples: { complaint_id: string; source_text: string; span: EvidenceSpan }[];
    }>;
  };
  example_complaints?: ComplaintExample[];
  recommendations: Recommendation[];
}

export interface Signal {
  id: string;
  detected_on: string;
  count: number;
  expected: number;
  ewma_upper: number;
  exposure_days: number;
  location_key: string;
  period_status: string;
  service: string;
  severity: string;
  week: number;
}

export interface EmergingIssue {
  issue: {
    service: string;
    location_key: string;
    lead_days: number | null;
    planned_start_date?: string;
    planted_start_date?: string;
    weekly_detected_on: string | null;
    monthly_detected_on: string | null;
  };
  weekly_alert: Signal | null;
  monthly_alert: Signal | null;
  series: { week: number; date: string; count: number; ewma: number | null; upper: number | null; expected: number | null }[];
}

export interface AlertsData {
  weekly: Signal[];
  monthly_baseline: Signal[];
  emerging: EmergingIssue[];
  coverage: string;
}

export interface ClosureItem {
  complaint_id: string;
  service: string;
  location_key: string;
  closed_at: number;
  score: number;
  components: Record<string, number>;
}

export interface ClosureQueueData {
  items: ClosureItem[];
  total: number;
  reviewed: number;
  offset: number;
  limit: number;
  available: boolean;
  summary: { service: string; location_key: string; closures: number; flagged: number }[];
}

export interface ImpactRate { reports: number; repeat_reports: number; rate: number }
export interface ImpactComparison {
  hotspot_id: string;
  service: string;
  location_key: string;
  control_location_key: string;
  intervention_week: number;
  start_week: number;
  end_week: number;
  treated: { pre: ImpactRate; post: ImpactRate };
  control: { pre: ImpactRate; post: ImpactRate };
  difference_in_differences: number;
  control_label: string;
}

export interface ImpactData { comparisons: ImpactComparison[]; description: string }

export interface EvaluationData {
  complaints: number;
  model_version: string;
  hotspots: { precision: number; recall: number; predicted: number; expected: number; true_positive: number };
  causes: { top_1_hits: number; top_2_hits: number; targets: number; top_1_accuracy: number; top_2_accuracy: number };
  closures: { precision: number; recall: number; expected: number; predicted: number; true_positive: number; reviewed: number };
  controls: { selected: number; total: number };
  decoys: { rejected: number; total: number };
  explanations?: Record<string, string>;
  limitations: string[];
}

export interface LabData {
  language_style: string;
  redacted_text: string;
  redaction_tags: string[];
  category: string | null;
  confidence: number | null;
  cause_evidence: { cause_code: string; spans: EvidenceSpan[] }[];
  nearest?: { complaint_id: string; text_redacted: string; similarity: number }[];
}

export interface LabSample extends LabData { title: string }
export interface ActivityData { items: DecisionEntry[]; total: number }

export const staticMode = /^(1|true)$/i.test(import.meta.env.VITE_STATIC ?? "");
const apiBase = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "");

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, options);
  if (!response.ok) {
    const problem = await response.json().catch(() => null);
    throw new Error(typeof problem?.detail === "string" ? problem.detail : "The data service could not complete the request.");
  }
  return response.json() as Promise<T>;
}

function post<T>(path: string, body: object): Promise<T> {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function staticData() { return import("./staticData"); }

export const api = {
  overview: (signal?: AbortSignal) => staticMode
    ? staticData().then(module => module.readOverview())
    : request<OverviewData>("/overview", { signal }),
  hotspots: (filters: Filters, signal?: AbortSignal) => {
    if (staticMode) return staticData().then(module => module.readHotspots(filters));
    const query = new URLSearchParams();
    if (filters.district) query.set("district", filters.district);
    if (filters.service) query.set("service", filters.service);
    return request<HotspotsData>(`/hotspots?${query}`, { signal });
  },
  caseFile: (id: string, signal?: AbortSignal) => staticMode
    ? staticData().then(module => module.readCase(id))
    : request<CaseData>(`/hotspots/${encodeURIComponent(id)}`, { signal }),
  alerts: (signal?: AbortSignal) => staticMode
    ? staticData().then(module => module.readAlerts())
    : request<AlertsData>("/alerts", { signal }),
  closures: (offset = 0, signal?: AbortSignal) => staticMode
    ? staticData().then(module => module.readClosures(offset))
    : request<ClosureQueueData>(`/closure-queue?limit=20&offset=${offset}`, { signal }),
  impact: (signal?: AbortSignal) => staticMode
    ? staticData().then(module => module.readImpact())
    : request<ImpactData>("/impact", { signal }),
  evaluation: (signal?: AbortSignal) => staticMode
    ? staticData().then(module => module.readEvaluation())
    : request<EvaluationData>("/evaluation", { signal }),
  analyze: (text: string) => staticMode
    ? Promise.reject<LabData>(new Error("A live data service is needed to analyze new text."))
    : post<LabData>("/complaint-lab/analyze", { text }),
  samples: () => staticData().then(module => module.readLabSamples()),
  decide: (id: string, decision: DecisionInput) => staticMode
    ? Promise.reject<DecisionEntry>(new Error("Saving a decision requires the live data service."))
    : post<DecisionEntry>(`/recommendations/${encodeURIComponent(id)}/decision`, decision),
  activity: (signal?: AbortSignal) => staticMode
    ? Promise.resolve<ActivityData>({ items: [], total: 0 })
    : request<ActivityData>("/activity", { signal }),
};
