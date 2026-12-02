import { api } from "../api";
import { fmt } from "../lib/timeline";
import { useApi } from "../useApi";

/** Two runs side by side: the release-gate verdicts (paired deltas) and per-item metrics. */
export function ComparePage({ a, b }: { a: string | null; b: string | null }) {
  const { data, error } = useApi(() => (a && b ? api.compare(a, b) : Promise.reject(
    new Error("pick two runs on the runs page"))), [a, b]);
  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">Loading…</p>;

  const metrics = data.gate.verdicts.map((v) => v.metric);
  return (
    <section>
      <p><a href="#/runs">← runs</a></p>
      <h1>Compare</h1>
      <p className="small">
        <b>A</b> (baseline) <a href={`#/runs/${encodeURIComponent(a!)}`}>{a}</a> &nbsp;vs&nbsp;
        <b>B</b> (candidate) <a href={`#/runs/${encodeURIComponent(b!)}`}>{b}</a>
        {data.config_changed && <span className="tag warn">config changed</span>}
      </p>

      <h2>Gate: <span className={data.gate.passed ? "pass" : "fail"}>
        {data.gate.passed ? "PASS" : "FAIL"}</span>
        <span className="muted small"> on {data.gate.compared_items.length} paired items</span></h2>
      <table>
        <thead><tr><th>metric</th><th className="num">A</th><th className="num">B</th>
          <th className="num">Δ (95% CI)</th><th>verdict</th></tr></thead>
        <tbody>
          {data.gate.verdicts.map((v) => (
            <tr key={v.metric}>
              <td>{v.metric}</td>
              <td className="num">{fmt(v.baseline)}</td>
              <td className="num">{fmt(v.current)}</td>
              <td className="num">{v.delta
                ? <>{v.delta.mean >= 0 ? "+" : ""}{fmt(v.delta.mean)}
                  <span className="muted small"> [{fmt(v.delta.lo, 3)}, {fmt(v.delta.hi, 3)}]</span></>
                : "–"}</td>
              <td><span className={`verdict ${v.verdict.replace("/", "")}`}>{v.verdict}</span></td>
            </tr>
          ))}
        </tbody>
      </table>

      <h2>Per item</h2>
      <table>
        <thead>
          <tr><th>item</th>{metrics.map((m) => <th key={m} className="num" colSpan={2}>{m} A → B</th>)}</tr>
        </thead>
        <tbody>
          {data.items.map((it) => (
            <tr key={it.id}>
              <td>{it.id}
                <div className="small">
                  <a href={`#/runs/${encodeURIComponent(a!)}/items/${encodeURIComponent(it.id)}`}>A</a>{" · "}
                  <a href={`#/runs/${encodeURIComponent(b!)}/items/${encodeURIComponent(it.id)}`}>B</a>
                </div></td>
              {metrics.map((m) => {
                const x = it.a[m], y = it.b[m];
                const d = x !== null && x !== undefined && y !== null && y !== undefined ? y - x : null;
                const cls = d === null || Math.abs(d) < 0.005 ? "" : d > 0 ? "up" : "down";
                return [
                  <td key={`${m}a`} className="num muted">{fmt(x)}</td>,
                  <td key={`${m}b`} className={`num ${cls}`}>{fmt(y)}</td>,
                ];
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
