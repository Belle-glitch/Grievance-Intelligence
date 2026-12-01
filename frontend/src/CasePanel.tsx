import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { api, staticMode } from "./api";
import type { CaseData, CauseFinding, ComplaintExample, Decision, DecisionEntry, EvidenceSpan, Recommendation } from "./api";
import "./case-panel.css";

const count = new Intl.NumberFormat("en-IN");
const scaled = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });
const metrics = [["complaints", "Complaints"], ["closures", "Closures"], ["reopens", "Reopened"]] as const;
const factorLabels: Record<string, string> = {
  complaint_lexicon_rate: "Cause phrases in complaints",
  closure_lexicon_rate: "Cause phrases in closure notes",
  prototype_similarity: "Similarity to known examples",
  repeat_rate: "Share of repeat complaints",
  reopen_rate: "Share of reopened complaints",
  peer_gap: "Difference from similar wards",
  reopen_delay: "Time before a complaint reopened",
  summer_evenings: "Reports on summer evenings",
  fast_closures: "Closures unusually soon after reporting",
  generic_remarks: "Closure notes with few details",
  no_visit: "Reports of a missed field visit",
  slow_first_response: "Slow first response",
  slow_closures: "Long time to close complaints",
  high_transfer_count: "Complaints passed between teams",
  remark_complaint_gap: "Closure notes that differed from reports",
};

const savedStatuses: Record<Decision, Recommendation["status"]> = {
  accept: "accepted", modify: "modified", reject: "rejected",
};

type Draft = {
  recommendationId: string;
  decision: "reject" | "modify";
  note: string;
};

type Feedback = { recommendationId: string; kind: "saved" | "error"; text: string };

function titleCase(value: string) {
  return value.replaceAll("_", " ").replace(/^./, (character) => character.toUpperCase());
}

function errorMessage(reason: unknown, fallback: string) {
  return reason instanceof Error ? reason.message : fallback;
}

function highlights(text: string, spans: EvidenceSpan[]): { content: ReactNode; marked: boolean } {
  const points = Array.from(text);
  const ranges = spans.filter(({ start, end, text: phrase }) => (
    Number.isInteger(start) && Number.isInteger(end) && start >= 0 && end > start && end <= points.length
    && points.slice(start, end).join("") === phrase
  )).sort((first, second) => first.start - second.start || second.end - first.end);
  if (!ranges.length) return { content: text, marked: false };

  const merged: { start: number; end: number }[] = [];
  for (const { start, end } of ranges) {
    const previous = merged.at(-1);
    if (previous && start < previous.end) previous.end = Math.max(previous.end, end);
    else merged.push({ start, end });
  }
  let cursor = 0;
  const content: ReactNode[] = [];
  for (const { start, end } of merged) {
    content.push(points.slice(cursor, start).join(""));
    content.push(<mark key={`${start}-${end}`}>{points.slice(start, end).join("")}</mark>);
    cursor = end;
  }
  content.push(points.slice(cursor).join(""));
  return { content, marked: true };
}

function complaintExamples(data: CaseData): ComplaintExample[] {
  const examples = new Map<string, ComplaintExample>();
  for (const example of data.example_complaints ?? []) {
    examples.set(example.complaint_id, { ...example, spans: [...(example.spans ?? [])] });
  }
  for (const cause of data.likely_causes) {
    for (const { complaint_id, source_text, span } of data.evidence.cause_text[cause.cause_code]?.examples ?? []) {
      if (span.source !== "complaint") continue;
      const existing = examples.get(complaint_id);
      if (existing && existing.source_text === source_text) existing.spans.push(span);
      else if (!existing) examples.set(complaint_id, { complaint_id, source_text, spans: [span] });
    }
  }
  return [...examples.values()].slice(0, 3);
}

function Excerpts({ data }: { data: CaseData }) {
  const examples = complaintExamples(data);
  return (
    <section className="case-section case-excerpts" id="case-complaint-examples" aria-labelledby="case-excerpts-title">
      <h3 id="case-excerpts-title">What people reported</h3>
      <p className="case-help">Redacted complaints. Highlighted words are clues used to suggest a cause.</p>
      {examples.length > 0 ? (
        <ul className="case-excerpt-list">
          {examples.map((example) => {
            const { content, marked } = highlights(example.source_text, example.spans);
            return (
              <li key={example.complaint_id}>
                <blockquote lang={/[\u0900-\u097f]/u.test(example.source_text) ? "hi" : undefined}>{content}</blockquote>
                {!marked && <p className="case-help">No cause phrase matched in this excerpt.</p>}
              </li>
            );
          })}
        </ul>
      ) : <p>No redacted complaint excerpts are available for this case.</p>}
      {examples.length > 0 && examples.length < 3 && <p className="case-help">This snapshot has fewer than three excerpts for this case.</p>}
    </section>
  );
}

function Timeline({ timeline }: { timeline: CaseData["timeline"] }) {
  const max = Math.max(1, ...timeline.flatMap((entry) => metrics.map(([key]) => entry[key])));
  return (
    <section className="case-section" id="case-timeline" aria-labelledby="case-timeline-title">
      <h3 id="case-timeline-title">What happened each week</h3>
      {timeline.length > 0 ? (
        <>
          <p className="case-help">Bars use the same scale across complaints, closures, and reopenings.</p>
          <div className="case-timeline-scroll" tabIndex={0} aria-label="Scrollable weekly timeline" role="region">
            <table className="case-timeline-table">
              <thead><tr><th scope="col">Reports</th>{timeline.map(({ week }) => <th key={week} scope="col">Week {week}</th>)}</tr></thead>
              <tbody>
                {metrics.map(([key, label]) => (
                  <tr key={key}>
                    <th scope="row">{label}</th>
                    {timeline.map((entry) => (
                      <td key={entry.week}>
                        <span className="case-timeline-number">{count.format(entry[key])}</span>
                        <span className="case-bar-track" aria-hidden="true">
                          <span className={`case-bar-fill case-bar-${key}`} style={{ width: `${entry[key] / max * 100}%` }} />
                        </span>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : <p>No timeline is available for this case.</p>}
    </section>
  );
}

function confidenceLabel(confidence: number) {
  if (confidence > 0.999 && confidence < 1) return "Over 99.9%";
  if (confidence > 0 && confidence < 0.001) return "Under 0.1%";
  return `${scaled.format(confidence * 100)}%`;
}

function Causes({ causes }: { causes: CauseFinding[] }) {
  return (
    <section className="case-section" aria-labelledby="case-causes-title">
      <h3 id="case-causes-title">Why these causes</h3>
      <p className="case-help">The bars show how many points each signal added to the cause score, out of a possible 100.</p>
      <div className="case-cause-grid">
        {causes.slice(0, 2).map((cause) => (
          <article key={cause.cause_code} className="case-cause">
            <h4>{cause.label}</h4>
            <p className="case-confidence">{confidenceLabel(cause.confidence)} confidence</p>
            <ul className="case-factor-list">
              {cause.factors.map(({ name, contribution }) => (
                <li key={name}>
                  <span className="case-factor-label">
                    <span>{factorLabels[name] ?? titleCase(name)}</span>
                    <span className="case-factor-points">{scaled.format(contribution * 100)} points</span>
                  </span>
                  <span className="case-bar-track" aria-hidden="true">
                    <span className="case-bar-fill" style={{ width: `${Math.min(100, Math.max(0, contribution * 100))}%` }} />
                  </span>
                </li>
              ))}
            </ul>
            {cause.what_would_change && <p className="case-change"><strong>What could change this finding</strong> {cause.what_would_change}</p>}
          </article>
        ))}
      </div>
    </section>
  );
}

function recommendationWithDecision(recommendation: Recommendation, entry: DecisionEntry): Recommendation {
  if (recommendation.id !== entry.recommendation_id) return recommendation;
  return { ...recommendation, status: savedStatuses[entry.decision], decision: entry };
}

export function CasePanel({ id, onDecision }: { id: string; onDecision: () => void }) {
  const [result, setResult] = useState<{ id: string; data?: CaseData; error?: string }>({ id });
  const [revision, setRevision] = useState(0);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [saving, setSaving] = useState(false);
  const noteInput = useRef<HTMLTextAreaElement>(null);
  const draftKey = draft?.recommendationId ?? null;
  const data = result.id === id ? result.data : undefined;
  const loadError = result.id === id ? result.error : undefined;

  useEffect(() => {
    const controller = new AbortController();
    api.caseFile(id, controller.signal).then((data) => {
      if (!controller.signal.aborted) setResult({ id, data });
    }).catch((error: unknown) => {
      if (controller.signal.aborted) return;
      setResult((previous) => ({
        id,
        data: previous.id === id ? previous.data : undefined,
        error: errorMessage(error, "The case file could not be loaded."),
      }));
    });
    return () => controller.abort();
  }, [id, revision]);

  useEffect(() => {
    if (draftKey) noteInput.current?.focus();
  }, [draftKey]);

  async function save(recommendationId: string, decision: Decision, note?: string) {
    setSaving(true);
    setFeedback(null);
    try {
      const entry = await api.decide(recommendationId, {
        decision,
        ...(decision === "reject" ? { reason: note } : decision === "modify" ? { modification: note } : {}),
      });
      setResult((previous) => previous.id === id && previous.data ? {
        id, data: { ...previous.data, recommendations: previous.data.recommendations.map((item) => recommendationWithDecision(item, entry)) },
      } : previous);
      setDraft(null);
      setFeedback({ recommendationId, kind: "saved", text: "Decision saved in Activity." });
      setRevision((value) => value + 1);
      onDecision();
    } catch (error) {
      setFeedback({ recommendationId, kind: "error", text: errorMessage(error, "The decision could not be saved.") });
    } finally {
      setSaving(false);
    }
  }

  function edit(recommendationId: string, decision: Draft["decision"]) {
    setFeedback(null);
    setDraft({ recommendationId, decision, note: "" });
  }

  function submitNote(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!draft || saving) return;
    const note = draft.note.trim();
    if (!note) {
      setFeedback({
        recommendationId: draft.recommendationId, kind: "error",
        text: draft.decision === "reject" ? "Enter a reason for rejection." : "Describe the change before saving.",
      });
      noteInput.current?.focus();
      return;
    }
    void save(draft.recommendationId, draft.decision, note);
  }

  if (!data) {
    return (
      <div className="case-panel" aria-busy={!loadError}>
        <h2 id="case-file-title">Case file</h2>
        {loadError ? (
          <div role="alert"><p>{loadError}</p><button className="button secondary" type="button" onClick={() => { setResult({ id }); setRevision((value) => value + 1); }}>Try again</button></div>
        ) : <p role="status">Loading the case file…</p>}
      </div>
    );
  }

  const { hotspot, timeline, likely_causes, recommendations } = data;
  return (
    <div className="case-panel">
      <header className="case-panel-header">
        <p className="case-location">{hotspot.district} · {hotspot.location_key}</p>
        <h2 id="case-file-title">{titleCase(hotspot.service)} in {hotspot.block || hotspot.location_key}</h2>
        <p>{count.format(hotspot.complaint_count)} complaints in the review window. {count.format(hotspot.reopen_count)} reopened.</p>
      </header>
      <Excerpts data={data} />
      <Timeline timeline={timeline} />
      <Causes causes={likely_causes} />
      <section className="case-section" aria-labelledby="case-interventions-title">
        <h3 id="case-interventions-title">Suggested interventions</h3>
        {staticMode && <p className="case-help">Connect the data service to save decisions and view them in Activity.</p>}
        {loadError && <p className="case-feedback case-feedback-error" role="alert">Unable to refresh the case. {loadError}</p>}
        {recommendations.map(({ id: recommendationId, status, decision, intervention }, index) => {
          const editing = draft?.recommendationId === recommendationId ? draft : null;
          const message = feedback?.recommendationId === recommendationId ? feedback : null;
          const noteId = `case-decision-note-${recommendationId}`;
          return (
            <details key={recommendationId} className="case-intervention" open={index === 0}>
              <summary>
                <span>{intervention.title}</span>
                <span className="case-status">{status === "proposed" ? "Awaiting decision" : titleCase(status)}</span>
              </summary>
              <div className="case-intervention-body">
                <p className="case-owner"><strong>Owner</strong> {intervention.owner_role} <span aria-hidden="true">·</span> {titleCase(intervention.effort)} effort</p>
                <ol>{intervention.steps.map((step, stepIndex) => <li key={stepIndex}>{step}</li>)}</ol>
                <p><strong>Check progress</strong> {intervention.success_indicator}</p>
                {intervention.standard_ref_note && <p className="case-help">{titleCase(intervention.standard_ref_note)}.</p>}
                {decision?.reason && <p><strong>Saved reason</strong> {decision.reason}</p>}
                {decision?.modification && <p><strong>Saved change</strong> {decision.modification}</p>}
                <div className="case-actions" aria-label={`Decide whether to ${intervention.title.toLowerCase()}`} role="group">
                  <button className="button" type="button" disabled={saving || staticMode} onClick={() => { setDraft(null); void save(recommendationId, "accept"); }}>Accept</button>
                  <button className="button secondary" type="button" disabled={saving || staticMode} onClick={() => edit(recommendationId, "modify")}>Modify</button>
                  <button className="button secondary" type="button" disabled={saving || staticMode} onClick={() => edit(recommendationId, "reject")}>Reject</button>
                </div>
                {editing && (
                  <form className="case-decision-form" onSubmit={submitNote}>
                    <label htmlFor={noteId}>{editing.decision === "reject" ? "Reason for rejection" : "Describe the change"}</label>
                    <textarea id={noteId} ref={noteInput} value={editing.note} required disabled={saving} rows={3} maxLength={1000}
                      onChange={(event) => setDraft({ ...editing, note: event.target.value })} />
                    <div className="case-actions">
                      <button className="button" type="submit" disabled={saving}>{editing.decision === "reject" ? "Save rejection" : "Save modification"}</button>
                      <button className="button secondary" type="button" disabled={saving} onClick={() => { setDraft(null); setFeedback(null); }}>Cancel</button>
                    </div>
                  </form>
                )}
                {message && <p className={`case-feedback case-feedback-${message.kind}`} role={message.kind === "error" ? "alert" : "status"}>{message.text}</p>}
              </div>
            </details>
          );
        })}
      </section>
    </div>
  );
}
