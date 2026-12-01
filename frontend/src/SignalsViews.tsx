import { useId } from "react";
import { api, type EmergingIssue, type ImpactComparison, type ImpactRate, type Signal } from "./api";
import languageEvaluation from "./language-evaluation.json";
import { useLoad } from "./useLoad";
import "./signals-views.css";

const count = new Intl.NumberFormat("en-IN");
const percent = new Intl.NumberFormat("en-IN", { style: "percent", maximumFractionDigits: 1 });
const decimal = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });
const estimate = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 });
const dateFormat = new Intl.DateTimeFormat("en-IN", { dateStyle: "medium", timeZone: "UTC" });
const shortDateFormat = new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "short", timeZone: "UTC" });

function dateLabel(value: string, short = false) {
  return (short ? shortDateFormat : dateFormat).format(new Date(value));
}

function serviceLabel(value: string) {
  return value.replaceAll("_", " ").replace(/^[a-z]/, letter => letter.toUpperCase());
}

function Pending({ loading, error, reload }: { loading: boolean; error: unknown; reload(): void }) {
  if (loading) return <p className="state-panel" role="status">Loading the dashboard data…</p>;
  return (
    <div className="state-panel" role="alert">
      <p>{error instanceof Error ? error.message : typeof error === "string" ? error : "The data could not be loaded."}</p>
      <button className="button secondary" type="button" onClick={reload}>Try again</button>
    </div>
  );
}

function leadLabel(issue: EmergingIssue["issue"]) {
  const days = issue.lead_days;
  if (days === null) return "No monthly warning is available for comparison.";
  if (days === 0) return "The weekly warning and the monthly report arrived on the same day.";
  const duration = `${count.format(Math.abs(days))} ${Math.abs(days) === 1 ? "day" : "days"}`;
  return <>The weekly warning arrived <strong>{duration} {days > 0 ? "before" : "after"}</strong> the monthly report.</>;
}

const chartLines = [
  { key: "count", title: "Reports received" },
  { key: "ewma", title: "Smoothed count" },
  { key: "upper", title: "Warning limit" },
] as const;

function AlertChart({ emerging }: { emerging: EmergingIssue }) {
  const chartId = useId();
  const points = emerging.series.slice(-18);
  const warning = emerging.weekly_alert;
  if (!points.length) return <p className="state-panel">The weekly series is unavailable in this snapshot.</p>;

  const warningIndex = warning ? points.findIndex(point => point.week === warning.week) : -1;
  const highestValue = Math.max(1, ...points.flatMap(point => [point.count, point.ewma ?? 0, point.upper ?? 0]), warningIndex < 0 ? 0 : warning?.count ?? 0);
  const interval = Math.max(1, Math.ceil(highestValue / 4));
  const ticks = [4, 3, 2, 1, 0].map(value => value * interval);
  const width = 640;
  const height = 230;
  const x = (index: number) => 6 + (width - 12) * index / Math.max(points.length - 1, 1);
  const y = (value: number) => 8 + (height - 16) * (1 - value / (interval * 4));
  const dateIndices = [...new Set([0, 1, 2, 3, 4].map(value => Math.round(value * (points.length - 1) / 4)))];

  function linePath(key: typeof chartLines[number]["key"]) {
    let open = false;
    return points.map((point, index) => {
      const value = point[key];
      if (value === null) {
        open = false;
        return "";
      }
      const command = `${open ? "L" : "M"}${x(index)},${y(value)}`;
      open = true;
      return command;
    }).join(" ");
  }

  return (
    <figure className="signal-chart">
      <h3>Weekly complaint counts</h3>
      <div className="signal-chart-grid">
        <div className="signal-chart-ticks" aria-hidden="true">
          {ticks.map(tick => <span key={tick}>{count.format(tick)}</span>)}
        </div>
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-labelledby={`${chartId}-title ${chartId}-summary`}>
          <title id={`${chartId}-title`}>Weekly {emerging.issue.service} complaint counts in {emerging.issue.location_key}</title>
          <desc id={`${chartId}-summary`}>
            {`The chart covers ${dateLabel(points[0].date)} through ${dateLabel(points[points.length - 1].date)}. The highest weekly count was ${Math.max(...points.map(point => point.count))}.`}
          </desc>
          {ticks.map(tick => <line key={tick} x1="0" x2={width} y1={y(tick)} y2={y(tick)} className="signal-gridline" vectorEffect="non-scaling-stroke" />)}
          {chartLines.slice().reverse().map(({ key }) => <path key={key} d={linePath(key)} className={`signal-series signal-series-${key}`} vectorEffect="non-scaling-stroke" />)}
          {warning && warningIndex >= 0 && <g>
            <line x1={x(warningIndex)} x2={x(warningIndex)} y1="8" y2={height - 8} className="signal-marker-line" vectorEffect="non-scaling-stroke" />
            <circle cx={x(warningIndex)} cy={y(warning.count)} r="5" className="signal-marker-point" vectorEffect="non-scaling-stroke" />
          </g>}
        </svg>
        <div className="signal-chart-dates" aria-hidden="true">
          {dateIndices.map(index => <span key={index} className={index > 0 && index < points.length - 1 ? "signal-chart-intermediate" : ""}>{dateLabel(points[index].date, true)}</span>)}
        </div>
      </div>
      <ul className="signal-legend" aria-label="Chart legend">
        {chartLines.map(({ key, title }) => <li key={key}><i className={`signal-key signal-key-${key}`} aria-hidden="true" />{title}</li>)}
        {warningIndex >= 0 && <li><i className="signal-key signal-key-marker" aria-hidden="true" />{warning?.period_status === "provisional" ? "Provisional weekly warning" : "Weekly warning"}</li>}
      </ul>
      <figcaption>The smoothed count reduces week-to-week noise. A warning is possible when that count passes the dashed limit, which follows the recent pattern.</figcaption>
    </figure>
  );
}

function warningPeriod(warning: Signal) {
  return `${count.format(warning.count)} ${warning.count === 1 ? "report" : "reports"} in ${count.format(warning.exposure_days)} ${warning.exposure_days === 1 ? "day" : "days"}`;
}

export function AlertsView() {
  const { data, loading, error, reload } = useLoad(api.alerts);
  const emerging = data?.emerging.find(item => item.issue.service === "tanker") ?? data?.emerging[0];
  const weeklyDate = emerging?.issue.weekly_detected_on ?? emerging?.weekly_alert?.detected_on;
  const monthlyDate = emerging?.issue.monthly_detected_on ?? emerging?.monthly_alert?.detected_on;
  const otherWarnings = data?.weekly.filter(item => item.id !== emerging?.weekly_alert?.id).slice(-5).reverse() ?? [];

  return (
    <div className="signals-view">
      <header className="view-heading"><h1>Emerging alerts</h1></header>
      {!data ? <Pending loading={loading} error={error} reload={reload} /> : emerging ? (
        <section className="signal-story" aria-labelledby="signal-story-title">
          <div className="signal-story-header">
            <div>
              <h2 id="signal-story-title">{serviceLabel(emerging.issue.service)} complaints {weeklyDate ? "spiked in" : "in"} {emerging.issue.location_key}</h2>
              <p>{weeklyDate ? leadLabel(emerging.issue) : "This snapshot has no weekly warning for the issue."}</p>
              {emerging.weekly_alert && <p className="signal-story-detail">
                The weekly warning followed <strong>{warningPeriod(emerging.weekly_alert)}</strong>. The recent pattern suggested about {estimate.format(emerging.weekly_alert.expected)} reports over that period.
              </p>}
            </div>
            <dl className="signal-dates">
              <div><dt>Weekly warning</dt><dd>{weeklyDate ? <time dateTime={weeklyDate}>{dateLabel(weeklyDate)}</time> : "None in snapshot"}</dd></div>
              <div><dt>Monthly report</dt><dd>{monthlyDate ? <time dateTime={monthlyDate}>{dateLabel(monthlyDate)}</time> : "None in snapshot"}</dd></div>
            </dl>
          </div>
          <AlertChart emerging={emerging} />
        </section>
      ) : <p className="state-panel">No emerging case is available in this snapshot.</p>}
      {otherWarnings.length > 0 && <section className="signals-additional" aria-labelledby="other-warnings-heading">
        <h2 id="other-warnings-heading">Other weekly warnings</h2>
        <div className="table-scroll">
          <table className="data-table">
            <thead><tr><th scope="col">Place and service</th><th scope="col">Warning date</th><th scope="col">Reports received</th><th scope="col">Reports expected over the same period</th></tr></thead>
            <tbody>{otherWarnings.map(item => <tr key={item.id}>
              <th scope="row">{item.location_key} · {serviceLabel(item.service)}</th>
              <td><time dateTime={item.detected_on}>{dateLabel(item.detected_on)}</time></td>
              <td>{warningPeriod(item)}</td><td>About {estimate.format(item.expected)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </section>}
    </div>
  );
}

function rateCell(value: ImpactRate) {
  return <><strong>{percent.format(value.rate)}</strong><small>{count.format(value.repeat_reports)} repeats out of {count.format(value.reports)} reports</small></>;
}

function changeLabel(value: number) {
  const points = Math.abs(value * 100);
  return value === 0 ? "No difference" : `${decimal.format(points)} percentage ${points === 1 ? "point" : "points"} ${value < 0 ? "lower" : "higher"}`;
}

function ImpactPair({ comparison }: { comparison: ImpactComparison }) {
  return (
    <section className="impact-pair" aria-labelledby={`impact-${comparison.hotspot_id}`}>
      <div className="impact-pair-heading">
        <div><h2 id={`impact-${comparison.hotspot_id}`}>{serviceLabel(comparison.service)} in {comparison.location_key}</h2><p>Action began in week {count.format(comparison.intervention_week)}.</p></div>
        <div className="impact-result"><strong>{changeLabel(comparison.difference_in_differences)}</strong><span>Change in the repeat rate after accounting for the change in the control.</span></div>
      </div>
      <div className="table-scroll">
        <table className="data-table impact-rates">
          <thead><tr><th scope="col">Place</th><th scope="col">Before the action</th><th scope="col">After the action</th><th scope="col">Change in repeat rate</th></tr></thead>
          <tbody>
            <tr><th scope="row">{comparison.location_key}<small>Action taken</small></th><td>{rateCell(comparison.treated.pre)}</td><td>{rateCell(comparison.treated.post)}</td><td>{changeLabel(comparison.treated.post.rate - comparison.treated.pre.rate)}</td></tr>
            <tr><th scope="row">{comparison.control_location_key}<small>{comparison.control_label}</small></th><td>{rateCell(comparison.control.pre)}</td><td>{rateCell(comparison.control.post)}</td><td>{changeLabel(comparison.control.post.rate - comparison.control.pre.rate)}</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function ImpactView() {
  const { data, loading, error, reload } = useLoad(api.impact);
  return (
    <div className="signals-view">
      <header className="view-heading"><h1>Impact</h1><p>Compare repeat complaints before and after an action with a similar place where no action was taken.</p></header>
      {!data ? <Pending loading={loading} error={error} reload={reload} /> : data.comparisons.length ? (
        <>
          <div className="impact-pairs">{data.comparisons.map(comparison => <ImpactPair key={comparison.hotspot_id} comparison={comparison} />)}</div>
          <p className="signals-note">These comparisons measure changes within the synthetic scenario.</p>
        </>
      ) : <p className="state-panel">No matched comparison is available in this snapshot.</p>}
    </div>
  );
}

function LanguageUnderstanding() {
  return (
    <section className="language-panel" aria-labelledby="language-panel-title">
      <h2 id="language-panel-title">How the language understanding works</h2>
      <div className="language-panel-grid">
        <ol className="language-panel-steps">
          <li>Clean the text and match common Hinglish spellings, such as pani and paani.</li>
          <li>Hide names, phone numbers and IDs. This happens before spelling matching or model analysis.</li>
          <li>Check short phrases against our list. For longer complaints, {languageEvaluation.encoder} compares meanings when installed.</li>
          <li>Find repeats using place, timing and similarity, then look for phrases that suggest likely causes.</li>
        </ol>
        <div>
          <h3>How often the category was correct</h3>
          <p className="language-test-note">Classifier results from the {languageEvaluation.source}. Cases sent for review count as misses.</p>
          <table className="data-table language-accuracy">
            <thead><tr><th scope="col">Language style</th><th scope="col">Correct category</th></tr></thead>
            <tbody>{languageEvaluation.scores.map(row => <tr key={row.style}>
              <th scope="row">{row.style}</th>
              <td><strong>{percent.format(row.correct / row.total)}</strong> ({row.correct} of {row.total})</td>
            </tr>)}</tbody>
          </table>
        </div>
      </div>
      <p className="signals-note">This test used made-up water-service complaints and had no mixed-script examples. Short complaints can get the wrong category even with a high score.</p>
    </section>
  );
}

export function EvaluationView() {
  const { data, loading, error, reload } = useLoad(api.evaluation);
  const rows = data ? [
    { name: "Hotspots found", value: percent.format(data.hotspots.recall), meaning: `${count.format(data.hotspots.true_positive)} of ${count.format(data.hotspots.expected)} known hotspots were found.` },
    { name: "Hotspot flags that matched", value: percent.format(data.hotspots.precision), meaning: `${count.format(data.hotspots.true_positive)} of ${count.format(data.hotspots.predicted)} flagged places matched a known hotspot.` },
    { name: "Correct cause listed first", value: percent.format(data.causes.top_1_accuracy), meaning: `The first suggestion matched the known cause in ${count.format(data.causes.top_1_hits)} of ${count.format(data.causes.targets)} cases.` },
    { name: "Correct cause in the first two", value: percent.format(data.causes.top_2_accuracy), meaning: `${count.format(data.causes.top_2_hits)} of ${count.format(data.causes.targets)} cases had their known cause among the first two suggestions.` },
    { name: "Closure flags that matched", value: percent.format(data.closures.precision), meaning: `${count.format(data.closures.true_positive)} of ${count.format(data.closures.predicted)} flagged closures were unverified in the simulation.` },
    { name: "Unverified closures found", value: percent.format(data.closures.recall), meaning: `${count.format(data.closures.true_positive)} of ${count.format(data.closures.expected)} simulated unverified closures were flagged.` },
  ] : [];

  return (
    <div className="signals-view">
      <header className="view-heading"><h1>Evaluation</h1><p>How the dashboard performed on simulated cases with known answers.</p></header>
      <LanguageUnderstanding />
      {!data ? <Pending loading={loading} error={error} reload={reload} /> : (
        <>
          <div className="table-scroll">
            <table className="data-table evaluation-table">
              <thead><tr><th scope="col">Check</th><th scope="col">Result</th><th scope="col">What it means</th></tr></thead>
              <tbody>{rows.map(row => <tr key={row.name}><th scope="row">{row.name}</th><td><strong>{row.value}</strong></td><td>{row.meaning}</td></tr>)}</tbody>
            </table>
          </div>
          <section className="evaluation-limits" aria-labelledby="evaluation-limit-heading">
            <h2 id="evaluation-limit-heading">What this test can tell us</h2>
            <ul>
              <li>All {count.format(data.complaints)} complaints in this test were synthetic. Cause checks covered {count.format(data.causes.targets)} known scenarios.</li>
              <li>The detector also flagged {count.format(data.controls.selected)} of {count.format(data.controls.total)} matched control places. These were comparison places without an intervention.</li>
              <li>The closure queue missed {count.format(data.closures.expected - data.closures.true_positive)} simulated unverified closures. A closure without a flag can still merit review.</li>
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
