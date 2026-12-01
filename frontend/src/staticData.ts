import demo from "./snapshot-data.json";
import wards from "./static-map.json";
import excerpts from "./static-complaints.json";
import type {
  AlertsData, CaseData, ClosureItem, ClosureQueueData, ComplaintExample, EmergingIssue, EvaluationData, Filters, Geometry,
  HotspotSummary, HotspotsData, ImpactComparison, ImpactData, LabSample, OverviewData,
  Recommendation,
} from "./api";

type SavedCase = Omit<CaseData, "recommendations"> & {
  recommendations: Omit<Recommendation, "id" | "status" | "decision">[];
};

const cases = demo.cases as unknown as SavedCase[];
const geometryByWard = wards as unknown as Record<string, Geometry>;
const complaintsByCase = excerpts as unknown as Record<string, ComplaintExample[]>;
const number = new Intl.NumberFormat("en-IN");

function summary(item: SavedCase): HotspotSummary {
  const hotspot = item.hotspot;
  const service = hotspot.service.replaceAll("_", " ").replace(/^./, letter => letter.toUpperCase());
  const duration = hotspot.end_week - hotspot.start_week + 1;
  const cause = item.likely_causes[0].label;
  const headline = `${service} complaints in ${hotspot.block || hotspot.location_key} keep coming back. ` +
    `There were ${number.format(hotspot.complaint_count)} complaints in ${duration} weeks, ` +
    `and ${number.format(hotspot.reopen_count)} reopened. The likely cause is ${cause.toLowerCase()}.`;
  return { ...hotspot, likely_cause: cause, headline };
}

export function readOverview(): OverviewData {
  const top = cases.slice(0, 3).map(summary);
  return {
    headline: top[0]?.headline ?? "No recurring hotspots were found.",
    counts: { ...demo.kpis, complaints: demo.snapshot.complaints, hotspots: cases.length },
    top_hotspots: top,
    snapshot: { ...demo.snapshot, synthetic: true },
  };
}

export function readHotspots(filters: Filters): HotspotsData {
  const hotspots = cases.map(summary).filter(item =>
    (!filters.district || item.district === filters.district) &&
    (!filters.service || item.service === filters.service));
  return {
    hotspots,
    districts: [...new Set(cases.map(item => item.hotspot.district))].sort(),
    services: [...new Set(cases.map(item => item.hotspot.service))].sort(),
    geojson: {
      type: "FeatureCollection",
      features: hotspots.flatMap(item => {
        const geometry = geometryByWard[item.location_key];
        return geometry ? [{
          type: "Feature" as const,
          id: item.id,
          geometry,
          properties: { ...item, hotspot_id: item.id },
        }] : [];
      }),
    },
  };
}

export function readCase(id: string): CaseData {
  const item = cases.find(item => item.hotspot.id === id);
  if (!item) throw new Error("Hotspot not found.");
  return {
    ...item,
    example_complaints: complaintsByCase[id],
    recommendations: item.recommendations.map(entry => ({
      ...entry, id: `${id}--${entry.intervention.code}`, status: "proposed", decision: null,
    })),
  };
}

export function readAlerts(): AlertsData {
  const emerging = demo.emerging as EmergingIssue[];
  return {
    emerging,
    weekly: emerging.flatMap(item => item.weekly_alert ? [item.weekly_alert] : []),
    monthly_baseline: emerging.flatMap(item => item.monthly_alert ? [item.monthly_alert] : []),
    coverage: "packaged_snapshot",
  };
}

export async function readClosures(offset: number): Promise<ClosureQueueData> {
  const module = await import("./static-closure-queue.json");
  const items = module.default as ClosureItem[];
  return {
    items: items.slice(offset, offset + 20), total: items.length, reviewed: demo.evaluation.closures.reviewed,
    offset, limit: 20, available: true, summary: [],
  };
}

export function readImpact(): ImpactData {
  return {
    comparisons: demo.impact.map(item => ({ ...item, control_label: "no action taken" })) as ImpactComparison[],
    description: "Repeat reporting before and after simulated interventions, compared with similar places with no action taken.",
  };
}

export function readEvaluation(): EvaluationData {
  return {
    ...demo.evaluation,
    limitations: [
      "The complaint records, places and interventions are synthetic.",
      "The hotspot detector also flagged matched controls.",
      "The closure queue missed many simulated unverified closures.",
    ],
  };
}

export function readLabSamples(): LabSample[] { return demo.samples as unknown as LabSample[]; }
