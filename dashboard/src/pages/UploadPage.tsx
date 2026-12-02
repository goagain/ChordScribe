import { useEffect, useState } from "react";
import { api, type Job, type JobOptions } from "../api";
import { ChordTimeline } from "../components/ChordTimeline";
import { useApi } from "../useApi";

/** Demo: upload a short clip, watch the job, download MusicXML/MIDI/PDF, play along the chords. */
export function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [localUrl, setLocalUrl] = useState<string | null>(null);
  const [opts, setOpts] = useState<Partial<JobOptions>>({ agent: true, explain: false, start_s: 0 });
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [audio, setAudio] = useState<HTMLAudioElement | null>(null);
  const recent = useApi(api.jobs, [job?.status]);

  useEffect(() => {                      // local playback without re-downloading the upload
    if (!file) return;
    const url = URL.createObjectURL(file);
    setLocalUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {                      // poll until the job settles
    if (!job || job.status === "done" || job.status === "failed") return;
    const t = setTimeout(() => api.job(job.id).then(setJob).catch((e: Error) => setError(e.message)), 1000);
    return () => clearTimeout(t);
  }, [job]);

  const submit = async () => {
    if (!file) return;
    setError(null); setJob(null);
    try { setJob(await api.createJob(file, opts)); } catch (e) { setError((e as Error).message); }
  };

  const chords = job?.summary.chords;
  const start = job?.options.start_s ?? 0;
  return (
    <section>
      <h1>Transcribe a clip</h1>
      <p className="muted small">Audio or video, up to the server's limit (60–90 s by default). Uploads stay
        on the server's storage and are never committed to the repo.</p>
      <div className="card">
        <div className="row">
          <input type="file" accept="audio/*,video/*,.ts,.mkv" aria-label="audio file"
                 onChange={(e) => { setFile(e.target.files?.[0] ?? null); setJob(null); }} />
          <label><input type="checkbox" checked={!!opts.agent}
                        onChange={(e) => setOpts({ ...opts, agent: e.target.checked })} /> review agent</label>
          <label><input type="checkbox" checked={!!opts.explain}
                        onChange={(e) => setOpts({ ...opts, explain: e.target.checked })} /> harmony notes</label>
          <label>start (s) <input type="number" min={0} step={1} style={{ width: 70 }} value={opts.start_s ?? 0}
                        onChange={(e) => setOpts({ ...opts, start_s: Number(e.target.value) })} /></label>
          <button className="primary" disabled={!file || (!!job && job.status !== "done" && job.status !== "failed")}
                  onClick={submit}>Transcribe</button>
        </div>
        {error && <p className="error">{error}</p>}
      </div>

      {job && <JobView job={job} />}
      {job?.status === "done" && chords && (
        <div className="card">
          {localUrl && <audio ref={setAudio} controls src={localUrl}
                              onLoadedMetadata={(e) => { e.currentTarget.currentTime = start; }} />}
          <ChordTimeline lanes={[{ name: "chords", segments: chords.map(([s, e, l]) => [s + start, e + start, l]) }]}
                         duration={start + (job.duration_s ?? Math.max(...chords.map((c) => c[1])))}
                         audio={audio} />
        </div>
      )}

      <h2>Recent jobs</h2>
      <table>
        <thead><tr><th>file</th><th>status</th><th>key</th><th>route</th><th>created</th></tr></thead>
        <tbody>
          {(recent.data ?? []).slice(0, 10).map((j) => (
            <tr key={j.id}>
              <td><button className="link" onClick={() => setJob(j)}>{j.filename}</button></td>
              <td><span className={`tag ${j.status}`}>{j.status}</span></td>
              <td>{j.summary.key ?? "–"}</td>
              <td className="small">{j.gpu_route ?? "–"}</td>
              <td className="small">{j.created_at.slice(0, 16).replace("T", " ")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function JobView({ job }: { job: Job }) {
  const s = job.summary;
  return (
    <div className="card">
      <div className="row between">
        <div><b>{job.filename}</b> <span className={`tag ${job.status}`}>{job.status}</span>
          {job.status !== "done" && job.status !== "failed" && <span className="muted"> {job.phase}…</span>}</div>
        <span className="muted small mono">{job.id}</span>
      </div>
      {job.error && <pre className="error">{job.error}</pre>}
      {job.status === "done" && (
        <>
          <p>Key <b>{s.key}</b> · {s.tempo_bpm?.toFixed(0)} BPM · {s.time_signature} · {s.melody_notes} melody notes
            {s.corrections != null && <> · {s.corrections} agent corrections</>}
            {s.llm_cost_usd != null && <> · LLM ${s.llm_cost_usd.toFixed(4)}</>}</p>
          <p className="muted small">separation on {s.separate_device ?? "–"} · route {job.gpu_route ?? "inline"}
            {s.patterns?.length ? <> · patterns: {s.patterns.join(", ")}</> : null}</p>
          <div className="row">
            {job.files.map((f) => <a key={f} className="button" href={api.fileUrl(job.id, f)} download>{f}</a>)}
          </div>
        </>
      )}
    </div>
  );
}
