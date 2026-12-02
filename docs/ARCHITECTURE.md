# ChordScribe architecture

> Status: Phase 1 (core pipeline + CLI). Later phases are sketched at the bottom so the
> boundaries we draw now make sense.

## 1. Data flow

```mermaid
flowchart LR
    IN[input.mp4 / .wav] --> EX[extract<br/>ffmpeg]
    EX -->|AudioRef| SEP[separate<br/>Demucs / passthrough]
    SEP -->|Stems| RH[rhythm<br/>beats, downbeats, tempo, meter]
    SEP -->|Stems.harmonic| KEY[key<br/>Krumhansl-Schmuckler]
    SEP -->|Stems.harmonic| CH[chords<br/>template+HMM / madmom]
    RH -->|BeatGrid| CH
    SEP -->|Stems.melody_source| MEL[melody<br/>pYIN / CREPE]
    RH --> Q[quantize<br/>seconds -> beat grid]
    CH -->|ChordSequence| Q
    MEL -->|Melody| Q
    Q -->|QuantizedScore| SC[score<br/>music21, MuseScore PDF]
    KEY -->|KeyEstimate| REV
    CH -->|ChordSequence| REV[review<br/>LLM agent via gateway<br/>agent.enabled]
    REV -->|corrected chords + key| HAR[harmony<br/>numerals, patterns,<br/>explanation]
    HAR --> SC
    KEY -->|KeyEstimate| SC
    SC --> OUT[(chords.lab · melody.mid · score.musicxml · analysis.json · score.pdf)]
```

Every arrow is a pydantic model (see `chordscribe/pipeline/models.py`). Stages never
talk to each other directly; the orchestrator (`chordscribe/pipeline/runner.py`) wires
outputs to inputs. That is what makes each stage independently testable and what lets
the Phase 4 agent call any stage as a tool with a typed schema.

## 2. Repo layout

```
chordscribe/
  cli.py             # Typer CLI: `chordscribe run`
  config.py          # PipelineConfig (pydantic), TOML loading
  cache.py           # content-addressed stage cache
  device.py          # cuda -> mps -> cpu selection
  synth.py           # tiny additive synth for synthetic test material (known ground truth)
  theory/            # music primitives shared by every layer (pipeline, annotations, agent)
    pitch.py         #   pitch classes, note spelling, MIDI <-> name
    chords.py        #   Harte chord labels: parse / format / pitch-class sets / music21 figures
  pipeline/
    models.py        # ALL stage I/O contracts in one file (read this first)
    base.py          # Stage protocol + StageContext
    audio_io.py      # load/save helpers, signal mixing
    features.py      # shared chroma / bass-chroma features
    extract.py       # ffmpeg -> wav (trim to max duration)
    separate.py      # Demucs or passthrough
    rhythm.py        # librosa beat tracking + downbeat/meter inference (madmom optional)
    key.py           # chroma key-profile correlation
    chords.py        # template + HMM recognizer (madmom optional), swappable backends
    melody.py        # pYIN/CREPE f0 -> note segmentation (configurable source stem)
    quantize.py      # seconds -> beats, snap to grid, monophonic cleanup
    score.py         # music21 MusicXML + MIDI + optional MuseScore PDF, transposition
    runner.py        # orchestrator: runs stages through the cache, records timings
  annotations/       # Phase 2: ground truth from scores
    models.py        #   ScoreData (symbolic, quarter lengths) / AnnotationItem (seconds) / TempoMap
    score_io.py      #   MusicXML: expand repeats -> sounding pitch -> parts, beats, key, chord symbols
    chord_infer.py   #   chords from piano notes: running bass, strong-beat rule, arpeggio pooling
    alignment.py     #   TempoMaps: score / fixed / beat tracking / synth + chroma-onset DTW
    annotate.py      #   `chordscribe annotate` orchestration, item I/O, alignment-check audio
    lab_io.py        #   .lab and beats.txt
    examples.py      #   Ode to Joy (public domain) test score, built in code
  llm/               # Phase 4: gateway (every model call goes through it)
    gateway.py       #   retries + backoff, fallback chains, rate limits, cost ledger
    providers/       #   anthropic (official SDK), scripted (tests)
    prompts/ + prompts.py  # versioned prompt files, id@version#hash, lock-file guard
    ratelimit.py, pricing.py, types.py
  agent/             # Phase 4: review/correction loop
    review.py        #   flag -> conversation with tools -> validate vs candidates -> apply
    tools.py         #   evidence tools: segment_profile, rerun_chords, beat_grid, key_scores...
    heuristic.py     #   rule-based provider (offline runs + ablation baseline)
    stages.py        #   `review` and `harmony` pipeline stages
  analysis/harmony.py  # Roman numerals, jianpu digits, 4536251-style patterns, modulations
  observability/     # Phase 5: OpenTelemetry (see docs/OBSERVABILITY.md)
    tracing.py       #   setup (--trace none|console|otlp), @traced decorator
    propagation.py   #   W3C trace context across API -> RQ -> GPU worker
    payloads.py      #   content-addressed store for prompts/outputs referenced from spans
  evals/             # Phase 3: evaluation and release gate
    dataset.py       #   items -> audio (filename+sha256 lookup, or regenerate from recipe)
    synthetic_suite.py # 8 songs with exact truth, regenerable in CI
    metrics.py       #   mir_eval chords/key/beats/melody; None != 0 for "not applicable"
    stats.py         #   bootstrap mean intervals, paired deltas
    runner.py        #   EvalRun: per-item results, slices, git SHA / config / dataset hashes
    gate.py          #   release-gate policy (min effect, significance, hard drop)
    metamorphic.py   #   transposition consistency (no labels needed)
    store.py, report.py, cli.py  # SQLite history, Markdown reports, CLI commands
tests/               # pytest; synthetic audio rendered on the fly, nothing binary committed
.github/workflows/   # eval-gate.yml: lint, types, tests, gate on every PR
data/annotations/    # committed ground truth: one directory per item (ADR-017)
data/examples/       # royalty-free example scores (committed)
data/evals/          # baseline.json + gate.toml + ci.toml (committed); history.sqlite (local)
data/scores/         # your scores (gitignored, ADR-023)
data/audio/          # local only, gitignored
docs/                # this file, DECISIONS.md, ANNOTATION_GUIDE.md (Phase 2)
```

Later phases added `annotations/` (2), `evals/` (3), `agent/` + `llm/` (4),
`observability/` (5), and in Phase 6:

```
chordscribe/api/     # settings.py (env), jobs.py (JobRecord + JSON store), queueing.py
                     # (inline | rq), gpu.py (cache warming + pickup-timeout fallback),
                     # tasks.py (run_job), worker.py (RQ worker CLI), app.py (FastAPI)
dashboard/           # React + TS (Vite): src/api.ts (typed client), lib/timeline.ts
                     # (tested helpers), components/ChordTimeline.tsx, pages/*
Dockerfile           # targets cpu (default) / cpu-models / gpu (ADR-049)
deploy/              # nas/, gpu-worker/, dev/, otel/, config/light.toml, spaces/
```

`theory/` is an addition to the proposed layout — see ADR-003.

## 3. Stage contract

```python
class Stage(ABC, Generic[InT, OutT]):
    name: ClassVar[str]                 # "chords"
    version: ClassVar[str]              # bump when output semantics change -> invalidates cache
    output_model: ClassVar[type[BaseModel]]
    resource: "cpu" | "gpu"             # property; routing + device selection (ADR-013/015)
    def config_fingerprint(self) -> dict[str, Any]   # backend + params that affect output
    def run(self, inp: InT, ctx: StageContext) -> OutT
```

`StageContext` gives the stage a work directory (a temp dir inside the cache entry),
`artifact_path(name)` to write to and `artifact_ref(name)` for the relative path to put in
the output, the torch device string, and a logger.

### Contracts (abridged — `pipeline/models.py` is authoritative)

| Stage | Input | Output |
|---|---|---|
| extract | `ExtractInput(source: FileRef, sample_rate, max_duration_s, start_s)` | `AudioRef(path, sha256, sample_rate, channels, duration_s)` |
| separate | `SeparateInput(audio: AudioRef)` | `Stems(mixture, vocals?, bass?, drums?, other?, separated: bool)` |
| rhythm | `RhythmInput(audio: AudioRef)` | `BeatGrid(beats[], downbeats[], beat_positions[], tempo_bpm, time_signature, confidence)` |
| key | `KeyInput(audio: list[AudioRef], is_mixture)` | `KeyEstimate(tonic, mode, confidence, scores{})` |
| chords | `ChordInput(audio: list[AudioRef], is_mixture, beats: BeatGrid)` | `ChordSequence(segments[ChordSegment(start,end,label,confidence,alternatives[])], backend)` |
| melody | `MelodyInput(audio: AudioRef)` — vocals / other / mixture per `melody.source` | `Melody(notes[Note(start,end,pitch,confidence)], backend, f0_path?)` |
| quantize | `QuantizeInput(melody, chords, beats)` | `QuantizedScore(notes[QNote], chords[QChord], time_signature, tempo_bpm, origin_beat_index, total_beats)` |
| score | `ScoreInput(quantized, key, melody, title)` | `ScoreArtifacts(musicxml_path, midi_path, pdf_path?, transposed_musicxml_path?)` |

Two fields exist specifically for later phases:

* `ChordSegment.confidence` and `.alternatives` (top-k labels with scores) are what the
  Phase 4 correction loop targets ("low-confidence segments") and what the LLM picks
  from, so it is constrained to acoustically plausible fixes.
* `RunReport.stages[]` (name, version, cache key, hit/miss, wall time) is the seed of
  Phase 5 tracing — the same boundaries become OTel spans.

## 4. Caching

Key = `sha256(stage.name, stage.version, stage.config_fingerprint(), fingerprint(input))`.

`fingerprint(input)` is the input model dumped to JSON with every `path` field removed.
Audio enters the graph only through `AudioRef`/`FileRef`, which carry a `sha256` of the
content, so the key depends on *what* the audio is, never *where* it lives. Renaming
`song.mp4` or running from another directory still hits the cache.

Layout: `<cache_root>/<stage>/<key[:2]>/<key>/{output.json, meta.json, <artifacts>}`
(`meta.json` = producing device, compute time, timestamp). Artifacts
(stems, f0 arrays, score files) are written into the entry directory, so a cached
output's paths are valid when it is reloaded. Writes go to a temp dir and are renamed
into place, so a crash never leaves a half-written entry that later reads as a hit.

Cache root: `$CHORDSCRIBE_CACHE_DIR`, default `./.cache/chordscribe` (gitignored).

## 5. Devices

`device.py` picks `cuda` → `mps` → `cpu`, overridable with `--device`. Only torch-based
backends (Demucs, CREPE) use it; the default librosa backends are CPU-only and fast
enough for 90 s clips. On MPS we set `PYTORCH_ENABLE_MPS_FALLBACK=1` so unsupported ops
fall back to CPU instead of crashing.

## 6. Outputs of `chordscribe run input.mp4 --out out/`

| File | Content |
|---|---|
| `chords.lab` | `start end label` per line, Harte syntax, `N` = no chord (mir_eval-compatible) |
| `melody.mid` | Melody notes at real (unquantized) times, so it aligns with the audio for note-F1 evals |
| `score.musicxml` | Lead sheet: quantized melody + chord symbols, key signature, tempo, meter |
| `score_<instrument>.musicxml` | Optional transposed part (e.g. Eb alto sax) |
| `score.pdf` | If MuseScore CLI is found |
| `analysis.json` | Everything: beat grid, key, chords (with confidence/alternatives), notes, config, per-stage report |

## 7. Later phases (where they plug in)

* **Phase 2 annotations** reuse `theory/` (Harte, spelling, transposition) and
  `synth.py`-style rendering for perfectly aligned baselines.
* **Phase 3 evals** call `runner.run_pipeline()` per dataset item; `analysis.json` and
  `chords.lab` are the scored artifacts; the cache makes re-scoring cheap.
* **Phase 4 agent** tools are thin wrappers over stage `run()` calls (e.g. rerun
  `chords` on a time range with another backend); typed contracts give the tool schemas.
* **Phase 5** (done): `@traced` on `run_pipeline`, `StageRunner.run`, the gateway, tools, the
  agent loop and the eval runner — one trace per job, stage classes untouched.
* **Phase 6** (done): the API and RQ workers call the same `run_pipeline()`.

## 8. Serving (Phase 6)

```
POST /api/jobs (multipart file + options JSON)
  → probe duration (413 if over the limit and no start_s) → uploads/<sha256>.<ext>
  → jobs/<id>/job.json {status: queued, trace_carrier} → backend.enqueue(run_job, id)
run_job (inline thread | RQ queue "default")
  → continued_trace(carrier) → [rq + demucs] dispatch_gpu_stages: warm_gpu_stages on "gpu",
    wait ≤ pickup timeout for a worker to *start* it, else cancel + re-enqueue on
    "cpu_fallback" (ADR-015/047) → run_pipeline (cache hits for warmed stages)
  → jobs/<id>/out/* + summary → status done | failed
GET /api/jobs/<id> (poll) · GET /api/jobs/<id>/files/<name> (allow-listed downloads)
GET /api/evals/runs | runs/<id> | compare?a&b | runs/<r>/items/<i> | items/<i>/audio (Range)
POST /api/evals/runs/<r>/items/<i>/corrections/<n>/review  → correction_reviews (SQLite)
/  → dashboard/dist (static)
```

Job state is a JSON file per job on the shared storage, not in Redis (ADR-046), so the API,
the NAS workers and the GPU worker all see the same state, and Redis holds only queues.
The dashboard reads eval runs from the SQLite history. Each `ItemResult.extra` stores the
predicted, pre-review and corrected chords, so the drill-down never re-runs the pipeline.
