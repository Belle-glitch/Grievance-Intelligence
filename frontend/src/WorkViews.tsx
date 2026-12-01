import { Fragment, useCallback, useState, type FormEvent } from "react";
import { api, staticMode, type ClosureItem, type LabData } from "./api";
import { useLoad } from "./useLoad";
import "./work-views.css";

const number = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });
const percent = new Intl.NumberFormat("en-IN", { style: "percent", maximumFractionDigits: 1 });
const shortDate = new Intl.DateTimeFormat("en-IN", { dateStyle: "medium", timeZone: "Asia/Kolkata" });
const activityDate = new Intl.DateTimeFormat("en-IN", {
  dateStyle: "medium", timeStyle: "short", timeZone: "Asia/Kolkata",
});

const closureReasons: Record<string, string> = {
  closure_speed_anomaly: "Closed faster than similar complaints",
  generic_remark: "Closure note gives few details",
  remark_complaint_gap: "Closure note does not clearly address the complaint",
  reopened_or_recomplained: "Complaint reopened or a related report arrived",
  no_visit: "Closure note suggests a field visit did not happen",
};
const decisions = { accept: "Accepted", modify: "Modified", reject: "Rejected" };
const languages: Record<string, string> = { hi: "Hindi", hinglish: "Hinglish", en: "English", mixed: "Mixed languages" };

function readable(value: string) {
  return value.toLowerCase().replaceAll("_", " ").replace(/^./, letter => letter.toUpperCase());
}

function LoadProblem({ message, retry }: { message: string; retry: () => void }) {
  return <div className="state-panel" role="alert">
    <p>{message}</p>
    <button type="button" className="button secondary" onClick={retry}>Try again</button>
  </div>;
}

function ClosureRow({ item }: { item: ClosureItem }) {
  const reasons = Object.entries(item.components)
    .filter(([, contribution]) => contribution > 0)
    .sort((first, second) => second[1] - first[1]);

  return <tr>
    <th scope="row">
      <span className="work-record-id">{item.complaint_id}</span>
      <span className="work-row-note">{readable(item.service)} · {item.location_key}</span>
    </th>
    <td>{shortDate.format(item.closed_at)}</td>
    <td className="work-score-cell">
      <strong>{number.format(item.score)}</strong><span> / 100</span>
      <div className="work-score-track" aria-hidden="true"><i style={{ width: `${item.score}%` }} /></div>
    </td>
    <td>
      {reasons.length > 0 ? <ul className="work-reasons">
        {reasons.map(([key]) => <li key={key}>{closureReasons[key] ?? readable(key)}</li>)}
      </ul> : "No specific reason supplied"}
    </td>
  </tr>;
}

export function ClosureView() {
  const [offset, setOffset] = useState(0);
  const load = useCallback((signal: AbortSignal) => api.closures(offset, signal), [offset]);
  const { data, error, loading, reload } = useLoad(load);

  return <section className="work-view" aria-labelledby="closure-view-title">
    <div className="view-heading">
      <h1 id="closure-view-title">Closure Review Queue</h1>
      <p>Find closed complaints worth a second look. A higher review score means more or stronger reasons to check the case.</p>
    </div>
    {error && <LoadProblem message={error} retry={reload} />}
    {loading && <p className="state-panel" role="status">Loading the review queue…</p>}
    {data && !loading && <>
      <p className="work-summary">
        <strong>{number.format(data.total)}</strong> closures flagged for review out of {number.format(data.reviewed)} scored.
      </p>
      {!data.available ? <p className="state-panel">This snapshot includes the totals. The local data service with the cached closure file provides the individual review rows.</p>
        : data.items.length === 0 ? <p className="state-panel">There are no review rows on this page.</p> : <>
          <div className="table-scroll" tabIndex={0} role="region" aria-label="Closure review queue">
            <table className="data-table work-closure-table">
              <thead><tr><th scope="col">Complaint and ward</th><th scope="col">Recorded closure</th>
                <th scope="col">Review score</th><th scope="col">Reasons to review</th></tr></thead>
              <tbody>{data.items.map(item => <ClosureRow key={item.complaint_id} item={item} />)}</tbody>
            </table>
          </div>
          <nav className="work-pagination" aria-label="Closure pages">
            <button className="button secondary" type="button" disabled={data.offset === 0}
              onClick={() => setOffset(Math.max(0, data.offset - data.limit))}>Previous</button>
            <p>Showing {number.format(data.offset + 1)}–{number.format(data.offset + data.items.length)} of {number.format(data.total)}</p>
            <button className="button secondary" type="button" disabled={data.offset + data.items.length >= data.total}
              onClick={() => setOffset(data.offset + data.limit)}>Next</button>
          </nav>
        </>}
    </>}
  </section>;
}

type TextMark = { start: number; end: number; kind: "identifier" | "evidence" };

function HighlightedComplaint({ result }: { result: LabData }) {
  const text = result.redacted_text;
  const points = Array.from(text);
  const marks: TextMark[] = result.cause_evidence.flatMap(cause => cause.spans)
    .filter(span => span.source === "complaint" && span.start >= 0 && span.end <= points.length &&
      span.start < span.end && points.slice(span.start, span.end).join("") === span.text)
    .map(span => ({ start: span.start, end: span.end, kind: "evidence" }));
  for (const token of text.matchAll(/\[([A-Z][A-Z_]+)\]/gu)) {
    if (!result.redaction_tags.some(tag => tag.replace(/^\[|\]$/gu, "") === token[1])) continue;
    const start = Array.from(text.slice(0, token.index)).length;
    marks.push({ start, end: start + token[0].length, kind: "identifier" });
  }

  const bounds = Array.from(new Set([0, points.length, ...marks.flatMap(mark => [mark.start, mark.end])]))
    .sort((first, second) => first - second);
  return <blockquote className="work-complaint" lang={result.language_style === "hi" ? "hi" : undefined}>
    {bounds.slice(0, -1).map((start, index) => {
      const end = bounds[index + 1];
      const part = points.slice(start, end).join("");
      const covered = marks.filter(mark => mark.start <= start && mark.end >= end);
      if (covered.some(mark => mark.kind === "identifier")) return <mark className="work-mask" key={start}>{part}</mark>;
      if (covered.length) return <mark className="work-evidence" key={start}>{part}</mark>;
      return <Fragment key={start}>{part}</Fragment>;
    })}
  </blockquote>;
}

function LabResult({ result }: { result: LabData }) {
  const category = result.category === "public_health_engineering/supply_timing/interruption"
    ? "Water supply interrupted"
    : result.category?.split("/").slice(1).map(readable).join(" / ");
  const phraseMatch = Boolean(category) && result.confidence === null;
  return <section className="work-lab-result" aria-labelledby="lab-result-title">
    <h2 id="lab-result-title">Analysis</h2>
    <dl className="work-lab-fields">
      <div><dt>Language</dt><dd>{languages[result.language_style] ?? readable(result.language_style)}</dd></div>
      <div><dt>Likely category</dt><dd>{category ?? "Needs review"}</dd></div>
      {phraseMatch && <div><dt>How it was matched</dt><dd>Short phrase match</dd></div>}
      {result.confidence !== null && <div><dt>Model confidence</dt><dd>{percent.format(result.confidence)}</dd></div>}
    </dl>
    {result.confidence !== null && <p className="work-muted">Confidence shows how strongly the model chose the category.</p>}
    {result.confidence === null && <p className="work-muted">Add a few more details about the affected service to help us understand the complaint.</p>}
    <h3>Redacted complaint</h3>
    <HighlightedComplaint result={result} />
    {result.redaction_tags.length > 0 && <p className="work-muted">Bracketed tags show where identifiers were masked.</p>}
    <h3>Cause evidence</h3>
    {result.cause_evidence.length > 0 ? <ul className="work-lab-causes">
      {result.cause_evidence.map(cause => <li key={cause.cause_code}>
        <strong>{readable(cause.cause_code)}</strong>
        {cause.spans.map(span => <q key={`${span.source}-${span.start}-${span.end}`}
          lang={result.language_style === "hi" ? "hi" : undefined}>{span.text}</q>)}
      </li>)}
    </ul> : <p className="work-muted">The pipeline found no phrase pointing to a likely cause.</p>}
  </section>;
}

function LiveLab() {
  const [text, setText] = useState("");
  const [result, setResult] = useState<LabData>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!text.trim() || busy) return;
    const submitted = text;
    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      const analysis = await api.analyze(submitted.trim());
      setResult(analysis);
      setText(current => current === submitted ? analysis.redacted_text : current);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "The analysis could not be completed. Try again.");
    } finally {
      setBusy(false);
    }
  }

  return <>
    <form className="work-lab-form" onSubmit={submit} aria-busy={busy}>
      <label htmlFor="complaint-text">Complaint text</label>
      <textarea id="complaint-text" value={text} onChange={event => setText(event.target.value)}
        maxLength={5000} rows={5} required />
      <div className="work-lab-actions">
        <button className="button" type="submit" disabled={busy || !text.trim()}>Analyze complaint</button>
        {busy && <span role="status">Analyzing the complaint…</span>}
      </div>
    </form>
    {error && <p className="state-panel" role="alert">{error}</p>}
    {result && <LabResult result={result} />}
  </>;
}

function SampleLab() {
  const { data, error, loading, reload } = useLoad(api.samples);
  const [sample, setSample] = useState(0);
  if (loading) return <p className="state-panel" role="status">Loading saved samples…</p>;
  if (error) return <LoadProblem message={error} retry={reload} />;
  if (!data?.length) return <p className="state-panel">No saved samples are available.</p>;
  return <>
    <div className="work-lab-select">
      <label htmlFor="complaint-sample">Saved pipeline example</label>
      <select id="complaint-sample" value={sample} onChange={event => setSample(Number(event.target.value))}>
        {data.map((item, index) => <option key={item.title} value={index}>{item.title}</option>)}
      </select>
    </div>
    <LabResult result={data[sample] ?? data[0]} />
  </>;
}

export function LabView() {
  return <section className="work-view" aria-labelledby="lab-view-title">
    <div className="view-heading">
      <h1 id="lab-view-title">Complaint Lab</h1>
      <p>{staticMode
        ? "Explore saved outputs from the complaint pipeline. Analysis of new text is available in the live dashboard."
        : "Paste a complaint to see how the pipeline masks identifiers, categorizes it, and highlights evidence."}</p>
    </div>
    {staticMode ? <SampleLab /> : <LiveLab />}
  </section>;
}

export function ActivityPanel() {
  const { data, error, loading, reload } = useLoad(api.activity);
  if (staticMode) return <p className="state-panel">Decision history is available in the live dashboard. This saved snapshot keeps the recommendations for review.</p>;
  if (loading) return <p className="state-panel" role="status">Loading the most recent decisions…</p>;
  if (error) return <LoadProblem message={error} retry={reload} />;
  if (!data?.items.length) return <p className="state-panel">No recommendation decisions have been saved yet.</p>;

  return <section className="work-activity" aria-label="Recent saved decisions">
    <p className="work-muted">Showing the newest {number.format(data.items.length)} of {number.format(data.total)} saved decisions.</p>
    <ol className="work-activity-list">
      {data.items.map(entry => <li key={entry.id}>
        <div className="work-activity-row">
          <strong>{decisions[entry.decision]}</strong>
          <time dateTime={entry.timestamp}>{activityDate.format(new Date(entry.timestamp))} IST</time>
        </div>
        <p className="work-record-id">{entry.recommendation_id}</p>
        {entry.reason && <p><strong>Reason</strong> {entry.reason}</p>}
        {entry.modification && <p><strong>Change</strong> {entry.modification}</p>}
      </li>)}
    </ol>
  </section>;
}
