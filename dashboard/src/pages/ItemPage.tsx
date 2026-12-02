import { useState } from "react";
import { api, type Correction, type Review } from "../api";
import { ChordTimeline, type Lane } from "../components/ChordTimeline";
import { displayLabel, fmt, formatTime } from "../lib/timeline";
import { useApi } from "../useApi";

/** Per-item drill-down: chord timeline (reference vs prediction vs pre-review), audio, corrections. */
export function ItemPage({ runId, itemId }: { runId: string; itemId: string }) {
  const { data, error, reload } = useApi(() => api.item(runId, itemId), [runId, itemId]);
  const [audio, setAudio] = useState<HTMLAudioElement | null>(null);
  const [audioError, setAudioError] = useState(false);
  const [showKept, setShowKept] = useState(false);

  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">Loading…</p>;

  const ref = data.reference.chords;
  const lanes: Lane[] = [{ name: "reference", segments: ref }];
  if (data.predicted) lanes.push({ name: "prediction", segments: data.predicted });
  if (data.raw) lanes.push({ name: "before review", segments: data.raw });
  const m = data.result.metrics;
  const kept = data.corrections.filter((c) => c.before === c.after).length;
  const proposed = data.corrections.length - kept;

  return (
    <section>
      <p><a href={`#/runs/${encodeURIComponent(runId)}`}>← {runId}</a></p>
      <h1>{itemId} <span className={`tag ${data.reference.label_quality}`}>{data.reference.label_quality}</span></h1>
      <p className="small">
        key: reference <b>{data.reference.key}</b> · predicted <b>{String(data.result.extra.predicted_key ?? "–")}</b>
        {" · "}majmin {fmt(m.chord_majmin)} · root {fmt(m.chord_root)} · beat F {fmt(m.beat_f)}
        {" · "}window {data.window_s}s
      </p>

      <div className="card">
        {!audioError
          ? <audio ref={setAudio} controls preload="metadata" src={api.audioUrl(itemId)}
                   onError={() => setAudioError(true)} />
          : <p className="muted small">No local audio for this item (audio files are never committed;
              set CHORDSCRIBE_AUDIO_DIRS). The timeline still works.</p>}
        {data.predicted
          ? <ChordTimeline lanes={lanes} duration={data.window_s} beats={data.reference.beats}
                           reference={ref} audio={audioError ? null : audio} />
          : <p className="muted">This run did not store predictions (older run) — re-run the eval.</p>}
        <p className="muted small">Click a chord to play from there. Red bars mark spans that
          disagree with the reference (root + major/minor).</p>
      </div>

      <div className="row between">
        <h2>LLM / agent corrections ({proposed} proposed, {kept} kept as-is)</h2>
        {kept > 0 && <label className="small"><input type="checkbox" checked={showKept}
          onChange={(e) => setShowKept(e.target.checked)} /> show kept decisions</label>}
      </div>
      {proposed === 0 && !showKept
        ? <p className="muted">The reviewer proposed no label changes for this item.</p>
        : <div className="corrections">
            {data.corrections.map((c, i) => (showKept || c.before !== c.after) && (
              <CorrectionCard key={i} c={c} review={data.reviews[String(i)]} audio={audio}
                onReview={(v, note) => api.review(runId, itemId, i, v, note).then(reload)} />
            ))}
          </div>}
    </section>
  );
}

function CorrectionCard({ c, review, audio, onReview }: {
  c: Correction; review?: Review; audio: HTMLAudioElement | null;
  onReview: (v: "accept" | "reject", note: string) => Promise<unknown>;
}) {
  const [note, setNote] = useState(review?.note ?? "");
  const [busy, setBusy] = useState(false);
  const send = (v: "accept" | "reject") => { setBusy(true); onReview(v, note).finally(() => setBusy(false)); };
  const status = c.before === c.after ? { cls: "", text: "kept" }
    : c.applied ? { cls: "pass", text: "applied" }
    : { cls: "warn", text: `blocked by guard${c.reject_reason ? `: ${c.reject_reason}` : ""}` };
  const play = () => { if (audio && c.start !== null) { audio.currentTime = c.start; void audio.play(); } };

  return (
    <div className={`card correction ${review?.verdict ?? ""}`}>
      <div className="row between">
        <div>
          <b>{c.kind}</b>{c.start !== null && <> @ <button className="link" onClick={play}>
            {formatTime(c.start)}–{formatTime(c.end ?? c.start)}</button></>}
          {" "}<span className="mono">{displayLabel(c.before)} → {displayLabel(c.after)}</span>
          {" "}<span className={`tag ${status.cls}`}>{status.text}</span>
        </div>
        <div className="muted small">{c.model} · {c.tool_calls} tool calls{c.prompt ? ` · ${c.prompt}` : ""}</div>
      </div>
      <p className="small">{c.rationale}</p>
      <p className="muted small">candidates: {c.candidates.map(displayLabel).join(", ") || "–"} ·
        acoustic conf {fmt(c.acoustic_confidence, 2)} · LLM conf {fmt(c.llm_confidence, 2)}</p>
      <div className="row">
        <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="note (optional)"
               aria-label="review note" />
        <button disabled={busy} className={review?.verdict === "accept" ? "primary" : ""}
                onClick={() => send("accept")}>Accept</button>
        <button disabled={busy} className={review?.verdict === "reject" ? "danger" : ""}
                onClick={() => send("reject")}>Reject</button>
        {review && <span className="muted small">reviewed {review.reviewed_at.slice(0, 16).replace("T", " ")}</span>}
      </div>
    </div>
  );
}
