# ChordScribe

ChordScribe turns a short music clip (audio or video, 60–90 s) into a lead sheet: key, tempo,
beats, a chord chart with Roman numerals, a melody line, MusicXML/MIDI/PDF and a harmony
report. A constrained LLM review agent sits on top of the pipeline. It may only choose among
labels the acoustic models proposed, it gathers evidence through tools, and a guard checks
every change. The project is really about how you develop an AI system whose output you can't
eyeball. There is a mir_eval-based eval harness with bootstrap confidence intervals and a
paired-delta **release gate in CI**. LLM calls go through a gateway with model routing,
fallbacks, rate limits and a cost ledger. Prompts are versioned and lock-checked. Each job is
traced end to end with OpenTelemetry (GenAI conventions, tail sampling) across API → queue →
remote GPU worker. A **React/TypeScript dashboard** lets you compare eval runs, drill into
items on a chord timeline with audio, and accept or reject the agent's corrections.

![Demo: upload a clip, play along the chord timeline, compare two eval runs, inspect a failing item](docs/demo.gif)

*Upload → chords and downloads → compare two eval runs → drill into a weak item (red bars are
errors against the reference). The clips are synthetic, and the pipeline's stage cache was
already warm, so the job finishes faster than a first run would.*

## Architecture

```mermaid
flowchart LR
  subgraph Client
    UI[React dashboard<br/>runs · compare · drill-down · upload]
  end
  subgraph NAS["NAS (CPU, Docker)"]
    API[FastAPI<br/>/api/jobs · /api/evals]
    R[(Redis<br/>LAN-only, ACLs)]
    W[RQ worker<br/>queue: default]
    FB[CPU fallback worker<br/>queue: cpu_fallback]
    S[(Shared storage<br/>uploads · job.json · stage cache)]
    OT[OTel collector<br/>tail sampling] --> J[Jaeger]
  end
  subgraph Desktop["Desktop (RTX 5080)"]
    G[GPU worker<br/>queue: gpu<br/>Demucs separation]
  end
  UI -->|upload / poll / review| API
  API -->|enqueue run_job| R --> W
  W -->|warm_gpu_stages| R --> G
  W -.->|no pickup in N s| FB
  G --> S
  FB --> S
  W --> S
  API --> S
  API & W & G -.->|OTLP| OT

  subgraph Pipeline["Pipeline (typed stages, content-addressed cache)"]
    direction LR
    E[extract] --> SP[separate] --> RH[rhythm] --> K[key] --> C[chords] --> M[melody]
    M --> RV[review agent<br/>LLM gateway] --> H[harmony] --> Q[quantize] --> SC[score]
  end
  W --- Pipeline
```

* **Pipeline:** every stage is its own module with pydantic input/output contracts. Outputs are
  cached by audio content hash + stage version + config fingerprint, so reruns are cheap and a
  GPU worker can "warm" a stage that the CPU orchestrator then reads as a cache hit.
* **Agent:** heuristic, replay, scripted or Claude providers behind one gateway. Haiku runs
  first and escalates to Opus. The agent can only pick among acoustic candidates.
* **Evals:** synthetic suite with exact truth (portable, regenerated in CI), rendered scores
  (gold), and real recordings with fan-score alignment (silver). Metrics are mir_eval
  item-level macro means with 95% bootstrap CIs. The gate uses paired deltas
  (`data/evals/gate.toml`).

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · 51 design decisions:
[docs/DECISIONS.md](docs/DECISIONS.md) · findings: [docs/EVAL_FINDINGS.md](docs/EVAL_FINDINGS.md) ·
tracing: [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) · deployment: [deploy/README.md](deploy/README.md).

## Eval results

There are 11 gold items: 8 synthetic songs, *Ode to Joy* rendered twice (built-in synth and
MuseScore) and a MuseScore render of 美丽的神话. Metrics cover the first 90 s, as item-level macro means with
95% bootstrap CIs.

| Run | chord root | chord majmin | majmin + inv | key (weighted) | beat F | melody onset F1 |
|---|---|---|---|---|---|---|
| Default pipeline (Demucs + pYIN melody) | 0.891 [0.80, 0.98] | 0.890 [0.80, 0.98] | 0.863 [0.75, 0.95] | 0.846 [0.67, 1.00] | 0.903 | 0.022 |
| CI config (no torch, pYIN) | 0.891 | 0.890 | 0.863 | 0.846 | 0.903 | 0.005 |
| CI config + review agent (heuristic-v2) | 0.888 | 0.887 | 0.860 | **0.891** | 0.903 | 0.005 |

These are hard cases, and the evals surfaced them:

| Item | chord majmin | key | beat F | Note |
|---|---|---|---|---|
| 美丽的神话, MuseScore render (gold) | 0.639 → 0.604 with agent | 0.50 → **1.00** with agent | 0.657 | the agent fixes the key but its two chord edits are wrong |
| 美丽的神话, official MV (silver, local only) | 0.625 | ambiguous label | 0.56 | real vocals and a band; fan score aligned with DTW |

### Known limitations

* **Melody is the weak part, and not usable as a transcription yet.** Onset F1 is 0.022 with
  Demucs + pYIN on the gold items, 0.005 without separation, and 0.13 on the official MV. Treat
  the melody line in the score as a placeholder. The chords, key and beats are the useful output.
* **Fast songs are tracked at half tempo** (F-3), which also drags their chord scores down.
* **The review agent's numbers come from the rule-based provider.** The Claude provider is
  implemented, but has not been benchmarked against the live API yet.

What the evals changed:
* Running chords on the Demucs stems *hurt* them: on the gold render, chord majmin was 0.412
  on the stems and 0.639 on the full mix. Chords now use the full mix and Demucs is kept for
  the melody (ADR-040).
* MuseScore renders start 70 ms late. The offset is now estimated automatically (F-13).
* The oracle "best candidate" ceiling bounds what the review agent could gain: +0.002 on
  synthetic audio and +0.14 on the real recording (F-9/F-10).

The gate ran on paired data for the agent arm: key **+0.045** [0.000, 0.136] and chords
−0.003 [−0.010, 0.000]. It passes under the policy, and the per-item view shows exactly where
each change comes from.

## Run it

**Docker Compose** (one container: API, dashboard and the light CPU pipeline; linux/amd64):

```powershell
curl.exe -fsSLO https://raw.githubusercontent.com/goagain/ChordScribe/main/docker-compose.yml
```
```powershell
docker compose up -d
```

Open http://localhost:8000 and upload a clip on **Transcribe**. Results are kept in a Docker
volume. The port is bound to localhost because the API has no login; set `BIND_ADDR` to a LAN
address to share it at home. To build the image from a checkout instead, use
`docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build`. To fill the **Eval runs** page, run the portable suite inside the container:

```powershell
docker compose exec app chordscribe eval --portable --config data/evals/ci.toml --history /data/evals/history.sqlite --out /data/evals/out
```

**Plain Docker:**

```powershell
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/goagain/chordscribe:latest
```

**Local development:**

```powershell
uv sync                                                    # core (CPU, librosa backends)
uv sync --extra separation --extra crepe                   # + Demucs, CREPE (CUDA 12.8 torch on Win/Linux)
uv run chordscribe demo-audio                              # royalty-free synthetic song + truth .lab
uv run chordscribe run data/audio/demo_synth.wav --out out/demo --agent --llm-provider heuristic
uv run pytest -m "not slow"
```

**API + dashboard in dev mode** (Vite proxies `/api` to port 8000):

```powershell
uv run uvicorn chordscribe.api.app:app --port 8000
```
```powershell
cd dashboard; npm ci; npm run dev                          # http://localhost:5173
```

**Evals and the release gate:**

```powershell
uv run chordscribe synth-dataset                                         # regenerate synthetic audio
uv run chordscribe eval --portable --config data/evals/ci.toml --gate    # what CI runs on every PR
uv run chordscribe eval --config data/evals/agent_heuristic.toml --name heuristic-agent
uv run chordscribe eval-compare runA/report.json runB/report.json        # paired ablation
```

The runs appear in the dashboard. Compare two of them and click into an item to see the
timeline and review corrections.

**Claude instead of the rule-based reviewer:** run `ant auth login` or set
`ANTHROPIC_API_KEY`, then pass `--llm-provider anthropic`. Costs are recorded per job.

**Tracing:** `docker compose -f deploy/dev/docker-compose.yml up -d` (Jaeger at
http://localhost:16686), then add `--trace otlp`, or set `CHORDSCRIBE_TRACING=otlp` for the API.

**Home-lab deployment** (NAS + RTX 5080 GPU worker over LAN, CPU fallback):
[deploy/README.md](deploy/README.md). **Hugging Face Spaces and GPU hosting:**
[deploy/spaces/README.md](deploy/spaces/README.md).

## License

Code is [MIT](LICENSE). The license does not cover the underlying compositions: the chord and
beat annotations for 美丽的神话 describe a copyrighted song and are included for evaluation only.
Optional dependencies keep their own licenses (madmom's pretrained models are non-commercial).

## Copyright

The repository contains only code, annotations, and synthetic or royalty-free examples. Audio
and video are gitignored and never committed. Melodies transcribed from copyrighted songs stay
in `*.local.*` files, and uploads stay on the server's storage.
