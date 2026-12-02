import { useState } from "react";
import { api } from "../api";
import { fmt } from "../lib/timeline";
import { useApi } from "../useApi";

const METRICS = ["chord_root", "chord_majmin", "chord_majmin_inv", "key_weighted", "beat_f",
  "melody_onset_f1"];

/** All eval runs, newest first; tick two to compare them. */
export function RunsPage() {
  const { data: runs, error } = useApi(api.runs, []);
  const [picked, setPicked] = useState<string[]>([]);
  const toggle = (id: string) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p.slice(-1), id]));

  if (error) return <p className="error">{error}</p>;
  if (!runs) return <p className="muted">Loading…</p>;
  if (runs.length === 0)
    return <p className="muted">No eval runs yet. Run <code>chordscribe eval run</code> first.</p>;

  return (
    <section>
      <div className="row between">
        <h1>Eval runs</h1>
        <a className={`button ${picked.length === 2 ? "" : "disabled"}`}
           href={picked.length === 2 ? `#/compare?a=${picked[0]}&b=${picked[1]}` : undefined}>
          Compare {picked.length}/2
        </a>
      </div>
      <table>
        <thead>
          <tr><th></th><th>run</th><th>created</th><th>git</th><th>config</th><th>items</th>
            {METRICS.map((m) => <th key={m} className="num">{m}</th>)}</tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.run_id} className={picked.includes(r.run_id) ? "selected" : ""}>
              <td><input type="checkbox" checked={picked.includes(r.run_id)}
                         onChange={() => toggle(r.run_id)} aria-label={`select ${r.run_id}`} /></td>
              <td><a href={`#/runs/${encodeURIComponent(r.run_id)}`}>{r.name}</a>
                <div className="muted small">{r.run_id}</div></td>
              <td className="small">{r.created_at.replace("T", " ").slice(0, 16)}</td>
              <td className="mono small">{r.git_sha?.slice(0, 7) ?? "–"}{r.git_dirty ? "*" : ""}</td>
              <td className="mono small">{r.config_hash.slice(0, 8)}</td>
              <td className="num">{r.items}</td>
              {METRICS.map((m) => <td key={m} className="num">{fmt(r.metrics[m])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
