import { useId, type KeyboardEvent } from "react";
import type { HotspotsData, OverviewData, Position } from "./api";
import "./overview.css";

type OverviewProps = {
  overview: OverviewData;
  hotspots: HotspotsData;
  filtered: boolean;
  onOpenCase: (id: string) => void;
};

type MapFeature = HotspotsData["geojson"]["features"][number];
type Hotspot = HotspotsData["hotspots"][number];

const stages = ["Complaints", "Find repeats", "Explain why", "Suggest a fix", "Check it worked"];
const count = new Intl.NumberFormat("en-IN");
const percent = new Intl.NumberFormat("en-IN", { style: "percent", maximumFractionDigits: 1 });
const date = new Intl.DateTimeFormat("en-IN", {
  day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
});

function wordLabel(value: string) {
  return value.replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase());
}

function reportingWindow(start: string, end: string) {
  return `${date.format(new Date(start))} – ${date.format(new Date(end))}`;
}

function rings(feature: MapFeature): Position[][] {
  const geometry = feature.geometry;
  return geometry.type === "Polygon" ? geometry.coordinates : geometry.coordinates.flat();
}

function activatePoint(event: KeyboardEvent<SVGGElement>, run: () => void) {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    run();
  }
}

function HotspotMap({ features, onOpenCase }: {
  features: MapFeature[];
  onOpenCase: OverviewProps["onOpenCase"];
}) {
  const gridId = useId();
  const coordinates = features.flatMap((feature) => rings(feature).flat());
  if (!coordinates.length) {
    return <p className="overview-map-empty">No wards to show for this selection.</p>;
  }

  const width = 500;
  const height = 242;
  const pad = 27;
  const west = Math.min(...coordinates.map((point) => point[0]));
  const east = Math.max(...coordinates.map((point) => point[0]));
  const south = Math.min(...coordinates.map((point) => point[1]));
  const north = Math.max(...coordinates.map((point) => point[1]));
  const longitudeScale = Math.cos(((north + south) / 2) * Math.PI / 180);
  const scale = Math.min(
    (width - 2 * pad) / Math.max((east - west) * longitudeScale, 0.13),
    (height - 2 * pad) / Math.max(north - south, 0.13),
  );
  const x = (longitude: number) => width / 2 + (longitude - (west + east) / 2) * scale * longitudeScale;
  const y = (latitude: number) => height / 2 - (latitude - (south + north) / 2) * scale;
  const marks = features.flatMap((feature) => {
    const shape = rings(feature);
    const exterior = shape[0];
    if (!exterior?.length) return [];
    const centre = exterior.reduce(([longitude, latitude], point) => (
      [longitude + point[0], latitude + point[1]]
    ), [0, 0]);
    const path = shape.map((ring) => ring.map(([longitude, latitude], index) => (
      `${index === 0 ? "M" : "L"}${x(longitude).toFixed(1)} ${y(latitude).toFixed(1)}`
    )).join(" ") + " Z").join(" ");
    return [{
      feature, path,
      cx: x(centre[0] / exterior.length),
      cy: y(centre[1] / exterior.length),
    }];
  });
  const districts = marks.filter((mark, index) => (
    marks.findIndex((item) => item.feature.properties.district === mark.feature.properties.district) === index
  ));

  return (
    <svg
      className="overview-map"
      viewBox={`0 0 ${width} ${height}`}
      role="group"
      aria-label="Map of synthetic wards with complaint hotspots"
    >
      <defs>
        <pattern id={gridId} width="26" height="26" patternUnits="userSpaceOnUse">
          <path d="M 26 0 H 0 V 26" className="overview-map-grid" />
        </pattern>
      </defs>
      <rect width={width} height={height} fill={`url(#${gridId})`} />
      <g className="overview-map-north" aria-hidden="true" transform="translate(474 27)">
        <text y="-6">N</text>
        <path d="M 0 1 L -4 13 L 0 10 L 4 13 Z" />
      </g>
      {marks.map(({ feature, path, cx, cy }) => {
        const { hotspot_id, district, service, location_key } = feature.properties;
        const label = `${wordLabel(service)} in ${district}, ${location_key}`;
        const open = () => onOpenCase(hotspot_id);
        return (
          <g
            key={feature.id}
            className="overview-map-point"
            role="button"
            tabIndex={0}
            aria-label={`Open case file for ${label}`}
            onClick={open}
            onKeyDown={(event) => activatePoint(event, open)}
          >
            <title>{label}</title>
            <path d={path} className="overview-map-ward" fillRule="evenodd" />
            <circle cx={cx} cy={cy} r="14" fill="transparent" />
            <circle cx={cx} cy={cy} r="7" className="overview-map-dot" />
          </g>
        );
      })}
      {districts.map(({ feature, cx, cy }) => (
        <text
          key={feature.properties.district}
          x={cx > width * 0.78 ? cx - 13 : cx + 13}
          y={cy + 5}
          textAnchor={cx > width * 0.78 ? "end" : "start"}
          className="overview-map-label"
          aria-hidden="true"
        >
          {feature.properties.district}
        </text>
      ))}
    </svg>
  );
}

function HotspotSentence({ hotspot, onOpenCase }: {
  hotspot: Hotspot;
  onOpenCase: OverviewProps["onOpenCase"];
}) {
  const weeks = hotspot.end_week - hotspot.start_week + 1;
  return (
    <li>
      <button
        type="button"
        className="overview-case-button"
        onClick={() => onOpenCase(hotspot.id)}
        aria-label={`Open case file for ${wordLabel(hotspot.service)} in ${hotspot.block || hotspot.location_key}`}
        aria-describedby={`overview-case-${hotspot.id}`}
      >
        <span className="overview-case-copy" id={`overview-case-${hotspot.id}`}>
          <span className="overview-case-place">
            {hotspot.block || hotspot.location_key}<span aria-hidden="true"> · </span>{wordLabel(hotspot.service)}
          </span>
          <span>{count.format(hotspot.complaint_count)} complaints in {weeks} {weeks === 1 ? "week" : "weeks"}. {count.format(hotspot.reopen_count)} reopened.</span>
          <span className="overview-case-cause">Likely cause: {hotspot.likely_cause}.</span>
        </span>
        <span className="overview-case-action" aria-hidden="true">View case</span>
      </button>
    </li>
  );
}

export function Overview({ overview, hotspots, filtered, onOpenCase }: OverviewProps) {
  const headline = filtered
    ? hotspots.hotspots[0]?.headline ?? "No hotspots match these filters."
    : overview.headline;
  const sentenceEnd = headline.indexOf(". ");
  const title = sentenceEnd < 0 ? headline : headline.slice(0, sentenceEnd + 1);
  const detail = sentenceEnd < 0 ? "" : headline.slice(sentenceEnd + 2);
  const stats = [
    { label: "Repeat complaint rate", value: overview.counts.repeat_rate === null
      ? "—" : percent.format(overview.counts.repeat_rate) },
    { label: "Open hotspots", value: count.format(overview.counts.open_hotspots) },
    { label: "Emerging alerts", value: count.format(overview.counts.emerging_alerts) },
    { label: "Recommendations awaiting a decision", value: count.format(overview.counts.recommendations_awaiting) },
  ];

  return (
    <div className="overview">
      <header className="overview-story">
        <div className="overview-story-copy">
          <h1>{title}</h1>
          {detail && <p>{detail}</p>}
        </div>
        <p className="overview-scope">
          <span>Reporting window</span>
          {reportingWindow(overview.snapshot.start_date, overview.snapshot.end_date)}
        </p>
      </header>

      <section className="overview-workflow" aria-labelledby="overview-how">
        <h2 id="overview-how">How it works</h2>
        <ol>
          {stages.map((stage, index) => (
            <li key={stage}>
              {index > 0 && <svg viewBox="0 0 18 10" width="18" height="10" aria-hidden="true"><path d="M1 5h15m-4-4 4 4-4 4" /></svg>}
              <span>{stage}</span>
            </li>
          ))}
        </ol>
      </section>

      <div className="overview-review">
        <section className="overview-ranked" aria-labelledby="overview-hotspots">
          <h2 id="overview-hotspots">Top hotspots</h2>
          {hotspots.hotspots.length > 0 ? (
            <ol className="overview-cases">
              {hotspots.hotspots.slice(0, 3).map((hotspot) => (
                <HotspotSentence key={hotspot.id} hotspot={hotspot} onOpenCase={onOpenCase} />
              ))}
            </ol>
          ) : <p className="overview-case-empty">Try another district or service.</p>}
        </section>
        <figure className="overview-map-panel">
          <figcaption>
            <h2>Hotspot map</h2>
            <p>Synthetic wards. Select a marker to open its case file.</p>
          </figcaption>
          <HotspotMap features={hotspots.geojson.features} onOpenCase={onOpenCase} />
        </figure>
      </div>

      <section className="overview-counts" aria-labelledby="overview-counts">
        <div className="overview-counts-heading">
          <h2 id="overview-counts">Snapshot counts</h2>
          <p>Across all districts and services</p>
        </div>
        <dl>
          {stats.map(({ label, value }) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
