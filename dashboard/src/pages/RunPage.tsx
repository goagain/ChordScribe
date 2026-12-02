import { api } from "../api";
import { fmt } from "../lib/timeline";
import { useApi } from "../useApi";

/** One run: per-metric summary with bootstrap intervals and the per-item table. */
export function RunPage({ runId }: { runId: string }) {
  const { data: run, error } = useApi(() => api.run(runId), [runId]);
  if (error) return <p className="error">{error}</p>;
  if (!run) return <p className="muted">Loading…</p>;

  const groups = Object.keys(run.summary);
  const metrics = [...new Set(groups.flatMap((g) => Object.keys(run.summary[g])))];

  return (
    <section>
      <p><a href="#/runs">← runs</a></p>
      <h1>{run.name}</h1>
      <p className="muted small">
        {run.run_id} · git {run.git_sha?.slice(0, 7) ?? "–"} · config {run.config_hash.slice(0, 8)} ·
        dataset {run.dataset_hash.slice(0, 8)} · window {run.max_duration_s}s
      </p>

      <h2>Summary (item-level macro mean, 95% bootstrap CI)</h2>
      <table>
        <thead><tr><th>group</th>{metrics.map((m) => <th key={m} className="num">{m}</th>)}</tr></thead>
        <tbody>
          {groups.map((g) => (
            <tr key={g}>
              <td>{g}</td>
              {metrics.map((m) => {
                const s = run.summary[g][m];
                return <td key={m} className="num">
                  {s ? <>{fmt(s.mean)} <span className="muted small">[{fmt(s.lo, 2)}, {fmt(s.hi, 2)}] n={s.n}</span></> : "–"}
                </td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>

      <h2>Items</h2>
      <table>
        <thead>
          <tr><th>item</th><th>labels</th><th>genre</th>
            {metrics.map((m) => <th key={m} className="num">{m}</th>)}<th className="num">fixes</th></tr>
        </thead>
        <tbody>
          {run.items.map((it) => {
            const fixes = Array.isArray(it.extra.corrections) ? it.extra.corrections.length : 0;
            return (
              <tr key={it.id}>
                <td>{it.skipped ? it.id
                  : <a href={`#/runs/${encodeURIComponent(run.run_id)}/items/${encodeURIComponent(it.id)}`}>{it.id}</a>}
                  {it.skipped && <div className="muted small">skipped: {it.skipped}</div>}</td>
                <td><span className={`tag ${it.tags.label_quality ?? ""}`}>{it.tags.label_quality ?? "–"}</span></td>
                <td className="small">{it.tags.genre ?? "–"}</td>
                {metrics.map((m) => <td key={m} className="num">{fmt(it.metrics[m])}</td>)}
                <td className="num">{fixes || ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
