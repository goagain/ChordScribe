# Architecture Decision Records

Short ADRs: **Context → Options → Choice → Trade-offs**. Newest at the bottom. Each one
should be explainable in two minutes.

---

## ADR-001 — Repo layout: one package, one contracts file

**Context.** The brief proposes `pipeline/ agent/ llm/ annotations/ evals/ api/ observability/`.
**Options.** (a) Multiple installable packages (monorepo workspaces); (b) one `chordscribe`
package with subpackages; (c) contracts scattered next to each stage.
**Choice.** (b), with every stage I/O model in a single `pipeline/models.py`. Later-phase
packages are created when their phase starts, not as empty placeholders.
**Trade-offs.** One package = one version and simple imports; we lose independent
versioning of e.g. the gateway, which we don't need. One contracts file is the fastest way
for a reviewer (or interviewer) to understand the whole data flow; it will grow, and can be
split by stage if it passes ~500 lines.

## ADR-002 — Stages are an abstract base class with pydantic in/out, wired by an orchestrator

**Context.** Hard constraint: every stage independently testable with a typed contract;
Phase 4 needs stages callable as LLM tools; Phase 5 needs a span per stage; this ADR's
sibling ADR-013 needs some stages to run on another machine.
**Options.** (a) A pipeline framework (Prefect, Dagster, Luigi); (b) plain functions;
(c) small classes implementing `Stage[In, Out]` (an ABC, not a `Protocol`: stages need
shared class attributes — `name`, `version`, `output_model` — and a default `resource`) with
`config_fingerprint()`, `run(inp, ctx)`, and a hand-written orchestrator. The orchestrator's
`run(stage: Stage[I, O], inp: I) -> O` is generic, so mypy rejects wiring the wrong input
model into a stage.
**Choice.** (c).
**Trade-offs.** No framework lock-in or scheduler to explain; the DAG is eight stages and
fits in one readable function. Classes (vs functions) give a natural home for backend
config and for `version`, which drives cache invalidation. Because inputs/outputs are
JSON-serializable pydantic models, a stage call can cross a process or machine boundary
(RQ job) unchanged, and the models double as tool schemas for the agent. We give up a
framework's UI/retries — Phase 5/6 add tracing and RQ retries where they're needed.

## ADR-003 — Add a `theory/` package

**Context.** Harte chord labels, pitch spelling and transposition are needed by the
pipeline (Phase 1), the annotation tools (Phase 2), the evals (Phase 3) and the agent's
harmonic analysis (Phase 4).
**Choice.** A dependency-free `chordscribe/theory/` package that every layer imports.
**Trade-offs.** One more directory than proposed, but it prevents the classic bug of two
slightly different chord parsers in the predictor and the scorer.

## ADR-004 — Content-addressed stage cache

**Context.** Reruns must be cheap (hard constraint); eval runs re-execute the pipeline over
a dataset many times.
**Options.** (a) `joblib.Memory`; (b) cache by input file path + mtime; (c) our own key:
`sha256(stage name, stage version, config fingerprint, input fingerprint)` where audio
enters only via `AudioRef/FileRef(sha256)` and `path` fields are excluded from the key.
**Choice.** (c), stored on the filesystem, written atomically (temp dir + rename).
**Trade-offs.** ~100 lines we own, but the key is explicit and explainable: change a
stage's params or bump its `version` → that stage and everything downstream misses;
rename/move the file → still hits. joblib hashes Python objects (including paths) and is
opaque. Risk: forgetting to bump `version` after changing a stage's logic serves stale
results — mitigated by a test fixture that clears the cache and by putting `version` right
next to the class name. Stored artifact paths are **relative to the cache root** so the
same cache works on the NAS and the GPU desktop (ADR-014). Each entry also has a
`meta.json` (producing device, compute time, timestamp), so a cache hit reports the device
that *computed* the result, not the one that read it.
**Bug this design surfaced (kept as a regression test).** `BeatGrid.downbeats` is a
computed field: serialized for readability, then rejected on load by `extra="forbid"`. The
cache treated that as a corrupt entry, so the rhythm stage silently never hit. Fixes:
contracts drop computed keys on input (every model round-trips through JSON), and invalid
entries now log a warning instead of being an invisible miss.

## ADR-005 — Audio extraction with ffmpeg; system binary first, bundled fallback

**Context.** Inputs are mp4/webm/mp3/wav; ffmpeg is the universal decoder, but not every
machine has it on PATH (this Windows dev box doesn't).
**Options.** (a) Require system ffmpeg; (b) PyAV; (c) system ffmpeg, else the static binary
shipped by `imageio-ffmpeg`.
**Choice.** (c). Output is 44.1 kHz stereo float WAV (Demucs' native format); analysis
stages resample to what they need.
**Trade-offs.** `imageio-ffmpeg` adds a ~30 MB wheel but zero manual setup on any OS. PyAV
would give in-process decoding but adds a compiled dependency and API surface we don't
need. **Duration limit:** clips longer than `max_duration_s` (default 90) are trimmed to
`[start_s, start_s + max_duration_s]` with a warning rather than rejected — the CLI user
can choose the window with `--start`; the Phase 6 API will reject instead (cost control).

## ADR-006 — Source separation: Demucs `htdemucs`, optional, with a passthrough backend

**Context.** Separation improves melody (pitch tracking on isolated vocals) and chords
(no drums/vocals in the chroma), but needs torch (~2.5 GB) and a weight download.
**Options.** Demucs v4 (htdemucs / htdemucs_ft), Spleeter (TF1, unmaintained), Open-Unmix
(lower SDR), MDX/BS-RoFormer (better SDR, less standard packaging).
**Choice.** Demucs `htdemucs` behind the `separation` extra. A `passthrough` backend returns
the mixture for every stem, so the pipeline runs without torch (CI, NAS-CPU tests,
synthetic clean inputs).
**Trade-offs.** htdemucs is the best-known, pip-installable, permissively-licensed option
and runs on CUDA/MPS/CPU. We use the stable 4.0.1 API (`pretrained.get_model` +
`apply.apply_model`) and do file I/O with soundfile to avoid torchaudio's shifting I/O
backends. RoFormer models would score higher; the backend interface makes that a later swap.
**Operational note (measured).** The Demucs loader issues an unauthenticated HEAD request to
the Hugging Face Hub on every model load; under rate limiting a 20 s clip took 60–86 s
instead of ~6 s. Workers set `HF_HUB_OFFLINE=1` once weights are in the persistent
`model-cache` volume (verified: same result, no network). Phase 6 also keeps the loaded model
in-process per worker instead of reloading per job.

## ADR-007 — Rhythm: librosa beat tracker + our own downbeat/meter inference (madmom optional)

**Context.** Need beats, downbeats, tempo, time signature.
**Options.** madmom (RNN+DBN, strong downbeats; last PyPI release is from 2018 and doesn't
build on Python 3.12/NumPy 2, but GitHub master does — verified on Windows/py3.12/NumPy 2.5);
BeatNet (madmom-dependent, real-time oriented);
librosa (dynamic-programming beat tracker, no downbeats, installs everywhere).
**Choice.** librosa for beats/tempo, plus a small, tested downbeat inference: for meters
{3, 4} and every phase, score how strongly the candidate downbeats coincide with
low-frequency onsets and chord-change (chroma novelty) peaks; pick the best. `madmom` is a
second, fully implemented backend (`--rhythm madmom`, RNN downbeat tracker + DBN, meters 3/4)
behind the `madmom` extra, pinned to a git commit.
**Trade-offs.** Downbeat accuracy of the heuristic will be clearly below madmom's on real
music — that's measurable in Phase 3 and is a good "baseline vs stronger model" story.
Installability on every target (Windows, M1, NAS container, CI — madmom needs a C compiler
and a git dependency) and environment-independent defaults won over accuracy. Defaults are
explicit config, never "use madmom if importable": an eval number must not depend on what
happened to be installed. If Phase 3 shows madmom clearly better, we flip the default in config.

## ADR-008 — Key: Krumhansl–Schmuckler correlation on CQT chroma

**Context.** Need a global key (tonic + mode) with a confidence.
**Options.** Key profiles (Krumhansl, Temperley, Albrecht–Shanahan); CNN key models
(madmom, essentia). **Choice.** Correlate the clip's mean chroma with the 24 rotated
Krumhansl–Kessler profiles; confidence = margin between best and second-best correlation;
all 24 scores are returned so the agent can reason about relative-key ambiguity
(C major vs A minor). **Trade-offs.** Simple, explainable, no weights; known weakness on
relative major/minor and modal music. Global key only — modulations are a Phase 4
(agent) concern using windowed scores.

## ADR-009 — Chords: chroma templates + HMM smoothing as the default, swappable backends

**Context.** "Evaluate madmom CNN, Chordino, BTC-style; pick one; keep it swappable."
**Options.**
* madmom CNN+CRF — strong majmin-only recognizer; git-only install (ADR-007).
* Chordino (NNLS chroma, Vamp plugin) — good, but needs the Vamp host + plugin binaries,
  painful on Windows and in containers.
* BTC (bidirectional transformer) — best accuracy and large vocabulary, but no maintained
  package; we'd vendor code and weights.
* Template matching on beat-synchronous chroma + Viterbi smoothing — transparent, no weights.

**Choice.** Template+HMM (`template_hmm`) is the default and the eval baseline; madmom
CNN+CRF is a second implemented backend (`--chords madmom`, majmin only, no posteriors —
it reports confidence 1.0 and no alternatives, itself a finding for Phase 4); BTC is the planned "strong model" for Phase 3/4 comparisons.
The recognizer emits per-segment **confidence** (mean posterior of the chosen label) and
**top-k alternatives** — exactly the signal the Phase 4 correction loop needs.
Vocabulary is configurable: `majmin` (default) or `sevenths` (adds 7, maj7, min7, dim);
inversions from a separate bass chroma (lowest CQT octaves).
**Trade-offs.** The baseline will be mediocre on dense mixes. That is deliberate: it gives
the LLM-correction ablation room to show a delta, and every error is explainable from the
chroma. Sevenths are off by default because template matching confuses C vs C7 often; the
eval will tell us whether that was right.

## ADR-010 — Melody: pYIN default, CREPE optional, configurable source stem

**Context.** Monophonic lead melody (usually vocals) → notes.
**Options.** pYIN (librosa, probabilistic YIN, CPU), CREPE (CNN, more robust, torch),
Basic Pitch (polyphonic note transcription, good for instruments).
**Choice.** `pyin` default; `crepe` via `torchcrepe` behind the `crepe` extra
(GPU-preferring). The source stem is configurable: `auto` (vocals when separated, else
mixture), `vocals`, `other`, `mixture`. Instrumental leads such as the alto sax end up in
Demucs' `other` stem, so `--melody-source other --melody crepe` is the intended setting for
sax recordings. Basic Pitch was **rejected for now**: basic-pitch 0.4 pins TensorFlow
< 2.15.1, which has no Python 3.12 wheels (verified with uv). Revisit by running its ONNX
model directly via onnxruntime if polyphonic leads (piano melody) become a requirement.
Note segmentation is a separate pure function (median-filter MIDI curve → split on
unvoiced frames or a sustained pitch change → drop notes < 80 ms → pitch = rounded median).
**Trade-offs.** pYIN needs no extra deps and is accurate on clean monophonic input. On an
unseparated mix it is essentially unusable — measured on the synthetic demo song it locks
onto the bass line; a high-pass/threshold sweep recovered at best 8/24 notes. We did not
add such tuning hacks: the pipeline logs a warning and separation is the fix. This is a
deliberate data point for the Phase 3 "full mix" difficulty tier. Keeping segmentation separate from f0
estimation means both f0 backends share the same, unit-tested note logic.

## ADR-011 — Quantization, score and MIDI outputs

**Choice.**
* Quantize: map seconds → fractional beat index by interpolating over the beat grid
  (linear extrapolation at the edges), snap to 1/4 beat (configurable), enforce
  monophony (truncate overlaps), fill gaps ≤ ½ beat into the previous note (sung notes end
  early; otherwise the sheet is full of sixteenth rests), chords snap to whole beats.
  Score beat 0 = first downbeat, moved back whole bars if anything starts earlier — leading
  rests instead of a partial pickup bar (simpler MusicXML, rarely wrong for 60–90 s clips).
* Melody is always notated in treble clef (treble-8vb if the median pitch is below G3);
  music21's automatic clef choice put the demo melody in bass clef.
* MusicXML via **music21** (chord symbols, key signature, meter, tempo, ties, transposition).
* `melody.mid` via **mido**, at *unquantized* times — it is the transcription aligned to the
  audio (what note-F1 evals score), while the MusicXML is the quantized, readable version.
* PDF via MuseScore CLI if found (`MUSESCORE_PATH`, PATH, standard install dirs); skipped
  with a log line otherwise.
* Transposition: an instrument table (concert, Bb trumpet/clarinet/tenor sax, Eb alto/bari
  sax, F horn) → extra `score_<instrument>.musicxml` in written pitch.

**Trade-offs.** music21 is heavy but is the only mature Python MusicXML writer.
pretty_midi was rejected because it imports `pkg_resources`, which recent setuptools
removed; mido is tiny and pure Python.

## ADR-012 — Python 3.12, light core, heavy models as extras

**Context.** Must run on CPU-only machines (NAS, CI) and on CUDA/MPS.
**Choice.** `requires-python >=3.11,<3.13` (pinned 3.12 via `.python-version`; 3.13+ wheels
for the torch audio stack are still patchy). Core deps are pure-DSP (librosa, music21…).
Torch-based models are extras: `separation`, `crepe`, `basic-pitch`. RTX 5080 (Blackwell,
sm_120) needs a CUDA 12.8+ torch build (torch ≥ 2.7, `cu128` index).
**Trade-offs.** Two install profiles to document, but the NAS image and CI stay small.

---

## ADR-013 — Deployment topology: NAS hub + remote GPU worker

**Context.** Hardware: a home NAS (AMD 8845HS, 8C/16T, iGPU only, Docker) that is always
on, and a desktop with an RTX 5080 that is sometimes on. GPU stages (Demucs, CREPE) are
10–50× faster on the 5080; everything else is cheap on CPU.
**Options.** (a) Everything on the desktop; (b) everything on the NAS (CPU only);
(c) NAS runs web/API, Redis, CPU workers and observability; the desktop runs a GPU worker
that connects to the NAS Redis over the LAN and consumes only a `gpu` queue.
**Choice.** (c).
* Queues: `default` (orchestration + CPU stages, NAS), `gpu` (GPU-preferring stages,
  desktop only), `cpu_fallback` (same code as `gpu`, served by NAS workers).
* Each stage declares `resource = "cpu" | "gpu"`; the orchestrator routes on that, so the
  routing is data, not scattered `if` statements.
* Stage outputs go to the shared content-addressed cache (ADR-004/014), so it doesn't
  matter which machine produced an entry; the job only passes small JSON contracts
  through Redis, never audio.
**Trade-offs.** Always-available service with opportunistic acceleration; more moving
parts (a LAN dependency, two compose files, cross-machine storage). The run report records
`device` per stage because CPU and GPU Demucs outputs differ slightly in floating point —
an eval regression must be attributable to code, not to which box happened to be awake.

## ADR-014 — Shared storage: NAS share mounted into containers, relative paths

**Context.** Both machines must read the uploaded audio and each other's artifacts
(stems written on the desktop are read by NAS CPU stages).
**Options.** (a) SMB/NFS share mounted on both; (b) MinIO (S3 API) on the NAS with
upload/download in each stage; (c) send bytes through Redis (no — stems are ~30 MB each).
**Choice.** (a): an SMB share on the NAS, mounted **inside the containers** at
`/data` via a Docker `cifs` volume on both sides (the NAS can bind-mount its local path).
The cache root is `/data/cache`, uploads `/data/uploads`. All paths stored in contracts
are relative to the storage root and resolved at read time.
**Trade-offs.** Zero new code paths: the filesystem cache from Phase 1 just works across
machines, and atomic `rename` on one share keeps cache writes crash-safe. Weaknesses: SMB
locking/latency (fine — one writer per cache key, files written once), and it ties us to a
LAN. MinIO is the documented alternative if this ever leaves the LAN or moves to cloud;
the `StageContext` already funnels artifact paths through one resolver, so an object-store
backend is a contained change. The compose files include an optional MinIO service for that.

## ADR-015 — GPU pickup timeout → CPU fallback on the NAS

**Context.** The desktop is often off or busy (gaming). A job must not wait forever.
**Choice.** For a `resource="gpu"` stage the orchestrator:
1. Checks the RQ worker registry for a live worker on `gpu` (heartbeat-based). None →
   go straight to step 4.
2. Enqueues on `gpu` and polls job status.
3. If still `queued` after `gpu_pickup_timeout_s` (default 20 s), calls `job.cancel()`.
   If cancel succeeds → step 4. If the job already moved to `started` (the GPU worker won
   the race), keep waiting for it under the normal execution timeout — never run twice.
4. Enqueue the same stage call on `cpu_fallback` (NAS workers) with the device forced to
   `cpu`, and record `fallback=true` in the run report and (Phase 5) as a span attribute.
A GPU job that *fails* (OOM, driver error) also falls back once to CPU; a CPU failure fails
the job. Before even enqueuing, the orchestrator checks the cache — a stage already
computed by either machine is never recomputed.
**Trade-offs.** Worst-case added latency = pickup timeout. Demucs on the 8845HS CPU is
roughly real-time for a 90 s clip, acceptable for a fallback. Polling (vs RQ callbacks)
is simple and the poll interval (0.5 s) is negligible for multi-second stages.

## ADR-016 — Redis security on the LAN

**Context.** Redis must accept connections from the desktop, so it can't bind to localhost
only; an open Redis is a well-known RCE vector (`CONFIG SET dir` + `SAVE`).
**Choice.**
* Port published only on the NAS LAN IP (`${NAS_LAN_IP}:6379:6379`), never `0.0.0.0`, and
  never forwarded on the router. NAS firewall additionally restricts 6379 to the desktop's IP.
* ACLs instead of a single `requirepass`: `default` user disabled; a `chordscribe` user with
  a strong generated password and `+@all -@dangerous` (no `CONFIG`, `FLUSHALL`, `DEBUG`,
  `KEYS`, `SHUTDOWN`…), restricted to keys we use (`~rq:*`, `~chordscribe:*`).
* Passwords come from a git-ignored `.env` / Docker secret; the repo ships `.env.example`.
* `protected-mode yes`, persistence via AOF in a named volume.
* TLS is optional (documented, not default): it's a trusted home LAN and Redis traffic
  carries only job metadata, not audio. Turning it on is a config change on both sides.
**Trade-offs.** ACL key patterns must be updated if RQ's key naming changes (covered by an
integration test in Phase 6). A VPN/WireGuard link would be needed before the GPU worker
could ever connect from outside the LAN — explicitly out of scope.

---

# Phase 2 — Annotations and ground truth

## ADR-017 — Annotation item format: one directory per item, audio referenced by hash

**Context.** Phase 3 evals need, per recording: chords, beats (with bar positions), key,
melody notes, plus tags for slicing. Audio is never committed (copyright).
**Options.** (a) One big CSV/JSON dataset file; (b) JAMS (the MIR standard JSON format);
(c) a directory per item with standard MIR files plus a typed JSON manifest.
**Choice.** (c): `data/annotations/<id>/` containing
* `chords.lab` — Harte, `start end label`, gaps filled with `N` (what `mir_eval` reads)
* `beats.txt` — `time position` per line (standard beat-annotation format)
* `melody.mid` + `melody.json` — the melody at sounding pitch
* `annotation.json` — `AnnotationItem` pydantic model with `schema_version`, tags
  (difficulty `synthetic | solo | full_mix`, genre, license), key, alignment method and
  quality, chord provenance (explicit vs inferred, per chord), source-score hash, and the
  audio's **sha256 + filename** — not a path.

The eval runner finds audio by hashing files in `data/audio/`, so items survive renames
and moves, and two checkouts with different local paths still agree.
**Trade-offs.** JAMS would be more "standard" but adds a dependency and verbosity we don't
need; our files *are* the formats JAMS wraps, and a JAMS exporter is a small add-on. The
`.lab` / `beats.txt` duplicate the JSON on purpose: they're human-diffable in PRs.
Internally everything symbolic is in quarter-length offsets (music21's unit); conversion
to seconds happens exactly once, through a `TempoMap` (ADR-021).

## ADR-018 — Score normalization: expand repeats → sounding pitch → strip ties

**Context.** MuseScore exports contain repeats/voltas, a transposing Eb alto sax part
(written a major sixth above sounding) and tied notes.
**Choice.** Always in this order: `expandRepeats()` (the audio plays the repeats), then
`toSoundingPitch()` (labels must be concert pitch — the recognizer hears sounding pitch;
verified that this also transposes the sax part's chord symbols and key signature), then
`stripTies()` (a tied note is one sounding note). Grace notes are dropped (zero duration in
the score, so unalignable). Parts are selected by name substring or 1-based index, and
**several parts can be combined** (`--melody-part 1,2`, `--harmony-part 3,4`):
* Melody: one line from one or more parts. Duets alternate singers, so the merge rule is
  "a new onset takes over; simultaneous onsets keep the highest pitch" (and the top note of
  any double stop). Default: the first transposing part, else the first part.
* Harmony: default is the **grand-staff piano** — every `PartStaff`, because music21 splits a
  piano's right and left hand into two parts. Using only the first staff (the original
  default) loses the bass: on a real duet score it produced labels like `A:maj7/7`,
  `F#:sus4`, `A:dim7` for a plain A / F#m song. Fallbacks: keyboard-named parts, then the
  last part; never a part already used for the melody.
**Trade-offs.** music21's repeat expansion handles repeat barlines and voltas reliably
(tested); D.S./D.C. al Coda support is partial — the tool warns when it sees such markings
and prints the expanded bar sequence so the user can check it.

## ADR-019 — Explicit chord symbols → Harte via pitch-class sets, not music21's `chordKind`

**Context.** Measured while prototyping: music21 parses `Bm7b5` with the right pitches but
reports `chordKind = "minor-seventh"`; `Cadd9` reports `"major"`, `C7b9`
`"dominant-seventh"`. A kind→Harte lookup table would silently mislabel those.
**Choice.** Convert each `ChordSymbol` from its root, bass and *actual pitch classes* with
`theory.chord_from_pitch_classes`: exact quality match, else the largest contained quality
plus Harte extensions (`C:maj(2)`, `C:7(b2)`), else an explicit interval list (`C:(5)`).
`N.C.` → `N`. A chord symbol lasts until the next one (or the end of the piece).
**Trade-offs.** Labels are as rich as what the arranger wrote. Evaluation reduces them to
the chosen vocabulary (majmin, sevenths) in `mir_eval`, so richness never hurts scoring.

## ADR-020 — Chord inference from the piano part when no symbols exist

**Context.** Many scores have no chord symbols, so chords must be derived from the piano
part — and those labels are less trustworthy than human-written ones.
**Choice.** Windowed pitch-class template matching on the symbolic notes:
1. Windows = every beat (default) or every half bar (`--chord-window half_bar`).
2. Per window: a pitch-class histogram weighted by sounding duration, plus a **running
   bass**: the window's lowest note replaces the current bass only if it is less than a
   fifth above it, so a bass struck on beat 1 still counts on beat 2 when only the upper
   chord sounds. (First version used each window's own lowest note and labelled every
   boom-chick bar as an inversion — C/3, G/5 — caught on the example score.)
3. *Full* windows (3+ significant pitch classes) are scored against every chord in the
   vocabulary (maj, min, 7, maj7, min7, dim, dim7, hdim7, aug, sus2, sus4) by cosine
   similarity, plus a bonus when the bass is the root; the bass then sets the inversion if
   it is a chord tone. A full window that fits the previous chord holds it.
4. *Thin* windows (≤ 2 pitch classes: a lone bass note, an arpeggio tone) can't name a chord
   by themselves. On a **strong beat** (downbeat, or mid-bar in even meters) a thin window
   that fits the *immediately following* full chord takes that chord. Every other thin
   window holds the previous chord — whether it is a chord tone or a passing/approach tone
   (a single note can't establish a chord; test: walking bass E-F-A under C must create
   neither an "F" on beat 3 nor an early F on beat 4). Empty windows (rests) → `N`.
   **Arpeggios** are the exception: a run of thin windows that *starts on a downbeat* is
   pooled and labelled from the union of its notes (C-E-G-C over four beats is a C chord
   that no single beat shows). Runs starting mid-bar are not pooled — after an established
   chord they are walking lines, and pooling E-F-A would invent an F chord.
   *Why the strong-beat rule (found by walking through a test case before coding it):* with
   a plain "hold if it fits" rule, the most common accompaniment pattern — bass on beat 1,
   chord on beat 2 ("boom-chick") — puts every chord change one beat late, because the new
   root (G) is usually a tone of the old chord (C). Restricting look-ahead to strong beats
   keeps walking-bass approach tones on weak beats from pulling the next chord in early.
5. Merge equal consecutive windows. Each chord stores `source="inferred"` and a confidence
   (best-vs-runner-up margin).

**Trade-offs.** Same family as the audio baseline (ADR-009) but on exact notes, so it is
far more reliable — yet still a model, which is why provenance is recorded and the guide
says to review low-confidence inferred chords. The bass-root bonus resolves the classic
ambiguities (C6 vs Am7/C, Em/C vs Cmaj7): the bass decides. 6th chords are deliberately
not in the vocabulary — they share pitch classes with min7 chords; see ANNOTATION_GUIDE.md.

## ADR-021 — Alignment: a TempoMap of beat anchors, built one of four ways

**Context.** Labels come in score time (beats); evaluation needs seconds in one specific
recording.
**Choice.** A `TempoMap` is a list of `(score_offset_ql, seconds)` anchors at every score
beat, linearly interpolated (and extrapolated with the edge slopes). Constructors:
* `score` — from the score's metronome marks. For audio rendered from the score; exact.
* `fixed` — `--bpm` (beats of the time signature: what the metronome clicks) and
  `--offset` (time of bar 1 beat 1). For metronome recordings.
* `beats` — run the pipeline's own beat tracker on the recording, correct tempo-octave
  errors against the score tempo (ratio ≈ 2 or ½ → drop or insert beats), anchor bar 1
  beat 1 to the detected beat nearest `--offset` (default: nearest the first onset), then
  pair beats one-to-one. For steady-tempo live recordings.
* `dtw` — synthesize the score (ADR-022) at its notated tempo, compute features for both
  signals, align with DTW (`librosa.sequence.dtw`, cosine cost), and map every score beat
  through the warping path. For rubato and tempo drift. Features = log CQT chroma **plus an
  onset-strength row**: chroma alone can't see a repeated pitch being re-attacked. Measured
  on a MuseScore render of the example: worst beat error 116 ms (chroma only) → 49 ms with
  the onset row (median 27 → 16 ms); on synthetic rubato (known truth) ~6 ms median either
  way. Onset weight kept at 1.0, not higher: in full mixes onsets are drum-dominated.

**DTW + beat refinement (added after the first real recording).** On a full-mix MV aligned
to a fan-made piano score, plain DTW had the right beat *identity* but ±200 ms local jitter
(score arrangement ≠ band arrangement): only 56% of beats within 70 ms of an independent
tracker. So `dtw` now refines by default (`--refine librosa|madmom|none`): each DTW beat
snaps to the nearest tracked beat if it is within 0.3 beat periods and keeps the
inter-beat interval within ±35% of DTW's; otherwise it keeps the DTW time. Results:
refine=librosa → 86% within 70 ms of madmom; refine=madmom → 73% of beats snapped, those
exact. Measuring this exposed a 40 ms systematic offset between librosa's and madmom's beat
definitions on the same audio — a reminder that "ground-truth beats" from a tracker inherit
its bias; Phase 3 beat metrics must use tolerance windows (±70 ms) and note the tracker.
Each item stores the method, its parameters and a quality number (beats: share of score
beats paired with a detected beat; dtw: 1 − mean path cost; plus `beats_snapped`).
**Options considered for DTW.** `synctoolbox` (multiresolution DTW + onset features: more
precise and memory-efficient) vs `librosa.sequence.dtw` (already a dependency). Chose
librosa; accuracy on synthetic rubato is measured in `tests/test_alignment.py`. synctoolbox
is the upgrade path if real recordings show onset errors above the eval tolerance, or if
full-length songs (> ~6 min → a ~250 MB cost matrix at this hop) become common.
**Trade-offs.** Beat-level anchors can't represent expressive timing within a beat; melody
onsets inherit up to half a DTW hop plus interpolation error. Acceptable for chord
evaluation, and documented as the noise floor for note-onset F1.

## ADR-022 — Synthetic baselines: deterministic additive render by default, MuseScore optional

**Context.** "Export synthesized audio of the score as a perfectly aligned baseline."
**Options.** (a) Our additive synth (`synth.py`); (b) FluidSynth + a General MIDI
soundfont; (c) MuseScore CLI audio export (realistic sounds, already installed here).
**Choice.** (a) by default: dependency-free, deterministic, and *exactly* aligned to the
score tempo map, so the "synthetic" tier measures the recognizer, not the alignment.
(c) via `--renderer musescore` for a more realistic synthetic tier — or any recording exported
from the score, passed as `--audio file --align score`. Such renders follow the notated tempo
but start late by a constant amount (measured: +70 ms on a MuseScore MP3 — encoder padding plus
player lead-in), which alone put 97% of beats outside the 70 ms eval tolerance. So the labels
use the notated tempo **plus an estimated offset**: DTW against the additive render gives a
per-beat deviation, its *median* is the offset (DTW slips on isolated beats and decaying tails;
the first version reported the *maximum* deviation, which those slips dominate). The share of
beats within ±100 ms of the offset is stored as the alignment quality; below 80% the tool warns
that the render has real tempo changes and suggests `--align dtw`. Verified on the MuseScore MP3:
automatic +69.7 ms vs the hand-tuned +70 ms, max beat difference 0.4 ms. FluidSynth was skipped: another binary and
soundfont for a middle ground we don't need.
**Trade-offs.** The additive render is timbrally unrealistic — a recognizer that is perfect
on it proves little, which is exactly why difficulty tiers exist (synthetic → solo → full mix).

## ADR-024 — Label quality: gold vs silver items

**Context.** The first real score supplied was a fan transcription ("not the official
score"), aligned with DTW and with inferred chords. Its labels are plausible, not
authoritative; scoring a model against them as if they were truth would punish the model
for the transcriber's choices.
**Choice.** `tags.label_quality`: `gold` (official score or chords verified by ear, and
alignment exact or verified with the check audio) or `silver` (fan transcription,
unreviewed inferred chords, unverified alignment). Set explicitly with `--label-quality`;
no auto-derivation, because only the annotator knows the score's provenance. Phase 3 reports
gold and silver separately, and the release gate uses gold only.
**Trade-offs.** Silver items are still valuable — for regression detection (did the model
*change*?) and for ablations — just not as absolute accuracy numbers.

## ADR-023 — Copyright of annotations: melodies of copyrighted songs stay local

**Context.** Hard constraint: the repo contains only annotations, code, and synthetic or
royalty-free material. Chord and beat annotations of commercial songs are routinely
published (Isophonics, McGill Billboard); a complete note-by-note melody transcription is
much closer to a copy of the composition itself.
**Choice.** Each item has a `license` tag: `public-domain | original | copyrighted`
(default `copyrighted`, the safe choice). For `copyrighted` items the melody is written as
`melody.local.mid` / `melody.local.json`, matched by a `*.local.*` rule in `.gitignore`;
chords, beats, key and metadata are committed as usual. Score files belong in
`data/scores/`, which is gitignored. The eval loader reads the melody from either place.
**Trade-offs.** Melody metrics for copyrighted items are only reproducible on a machine
that has the local files — acceptable, and Phase 3 reports will mark such items. This is a
policy call for the repo owner; it's one flag per item.

---

# Phase 3 — Evals and release gate

## ADR-025 — Eval dataset: audio by hash, portable items regenerated from recipes

**Context.** The eval must run in GitHub Actions, which has no copyrighted audio (never
committed), and locally against real recordings stored anywhere (e.g. a NAS).
**Choice.**
* Items find their audio by **filename + sha256** in `--audio-dir` directories (hashes
  cached by path/size/mtime — a 1 GB video isn't re-hashed each run). Filenames are
  glob-escaped (a real MV name contained `[ 官方MV ]`, which `rglob` read as a pattern).
* Items that can be rebuilt anywhere carry an `audio_recipe`: a synthetic-suite song, or a
  score committed in `data/examples/` rendered additively (or by MuseScore when installed).
* `--portable` evaluates only recipe items, always regenerating, so a local run and CI
  evaluate *the same thing*. Regenerated audio may differ in the last bits across
  platforms (libm, BLAS); measured effect on Linux vs Windows: Δ −0.003 on chord metrics.
* A **synthetic suite** of 8 songs (`chordscribe synth-dataset`) gives the gate statistical
  power: key/tempo/meter/minor/sevenths/inversions/no-drums variants with exact truth.
* Each recording is evaluated over a window (default 90 s, the pipeline's limit); labels
  are clipped to it.
**Trade-offs.** The CI gate only sees synthetic audio — it catches regressions in code
paths, not real-world accuracy. Real recordings are evaluated locally and reported, and
the gate's job is narrowly "did this PR make things worse on the portable set".

## ADR-026 — Metrics: mir_eval, with "not applicable" kept distinct from zero

**Context.** Results must be comparable with the MIR literature and explainable.
**Choice.** `mir_eval` (the reference implementation used by MIREX; new dependency, pure
Python): chord root / majmin / sevenths with and without inversions (duration-weighted
accuracy), segmentation, MIREX weighted key score (fifth .5, relative .3, parallel .2) and
exact key, beat and downbeat F-measure (±70 ms, first 5 s trimmed), melody note F1 with
50 ms onset tolerance, onset-only and onset+offset (20%).
**Detail that matters.** When no reference chord is comparable under a vocabulary (e.g. a
power chord under majmin), `mir_eval.chord.evaluate` returns **0** with a warning. We
compute the comparison ourselves and return `None` (excluded from means). Same for
missing local melody files (ADR-023).

## ADR-027 — Aggregation: item-level macro means with bootstrap intervals; paired deltas

**Context.** Eval sets are small (10–20 items); a single number hides uncertainty.
**Choice.** Average per item (macro), report a 95% bootstrap interval over items (2000
resamples, fixed seed → reproducible). Runs are compared **paired**: per-item
differences, bootstrapped — item difficulty cancels out, so real changes are detectable
with few items. Slices: difficulty, genre, label quality.
**Trade-offs.** Macro means weight a 20 s item like a 90 s one (MIREX weights by duration);
we prefer "every song counts equally" for a dataset this small. Bootstrap intervals are
approximate with n ≈ 10 — the gate therefore also has a hard floor (ADR-029).

## ADR-028 — Storage: SQLite run history locally, baseline as committed JSON

**Context.** "Store run history keyed by git SHA and config" — and the gate in CI needs a
baseline it can read.
**Choice.** Every run is written to `data/evals/history.sqlite` (gitignored; tables
`runs` with the full JSON report, and long-format `item_metrics` for SQL slicing; the
Phase 6 dashboard reads it) and to `out/evals/<run_id>/report.{json,md}`. Each run
records git SHA + dirty flag, a **config hash** (everything that changes outputs; excludes
cache path and device), and a **dataset hash** (labels, not timestamps).
The baseline is a run JSON committed at `data/evals/baseline.json`; updating it is an
explicit act (`--update-baseline`) that shows up in a PR diff next to the change that
justifies it.
**Trade-offs.** A binary SQLite file in git would be unreviewable and conflict-prone; a
JSON baseline is ~20 KB and diffable.

## ADR-029 — Release gate policy

**Context.** Eval results are noisy (platform float differences now; LLM nondeterminism in
Phase 4). A gate must not cry wolf, and must not let real regressions through.
**Choice.** `chordscribe eval --portable --config data/evals/ci.toml --gate`, policy in
`data/evals/gate.toml`. For each gated metric (root, majmin, majmin+inv, key, beat F,
melody onset F1), on **gold** items present in both runs:
* **fail** — mean drop > `hard_drop` (0.05), even if not significant: big drops on a small
  set must not hide behind wide intervals;
* **fail** — mean drop > `min_effect` (0.02) *and* the paired 95% interval is entirely < 0;
* **warn** — drop > `min_effect` but not significant;
* **improved** — gain > `min_effect` and significant; **pass** otherwise.
Also: comparing different pipeline configs is an error (exit 2) unless
`--allow-config-change`; no gold items in common fails; baseline items that could not be
evaluated (e.g. MuseScore missing in CI) are listed as warnings.
`min_effect = 0.02` is ~6× the measured cross-platform noise (0.003). The CI config is
CPU-only and core-dependency-only (passthrough separation, librosa, template HMM, pYIN):
the whole job runs in about a minute.
**Validated:** the job was run end to end in a Linux container
(`ghcr.io/astral-sh/uv:python3.12-bookworm-slim`): lint, mypy, tests, gate exit 0.
**Trade-offs.** Silver items never block a PR (they are reported). A fixed `min_effect`
across metrics is crude; per-metric thresholds are a one-line change in `gate.toml`.

## ADR-030 — Metamorphic eval: transposition consistency

**Context.** Labels are expensive and sometimes unreliable (silver); some properties can
be checked without labels.
**Choice.** `--metamorphic -2,2`: pitch-shift the evaluated window by k semitones
(`librosa.effects.pitch_shift`), rerun, and measure majmin agreement between
transpose(est(original), k) and est(shifted), plus key consistency. Runs on any item.
Informational, not gated (pitch shifting itself adds artifacts).
**Why it earned its place.** It exposed a failure labelled accuracy did not: on
`synth_fast_e_150` shifted −2, the whole song collapsed to a single `N` segment
(see EVAL_FINDINGS.md F-5).

## ADR-031 — First change made under the gate: bass-chroma band E1–D#3

**Context.** Phase 2 noticed `G/5` instead of `G`; Phase 3's first baseline quantified it:
`majmin_inv` 0.873 vs `majmin` 0.916, concentrated on the Ode to Joy items (0.80 vs 0.95).
Cause: the bass-chroma band reached D#4, so sustained melody notes counted as bass.
**Change.** Two octaves, E1–D#3; chords stage version 1 → 2 (cache invalidation).
**Gate result.** majmin+inv +0.024, 95% CI [−0.013, +0.070] → *pass* (not "improved":
not significant over 10 items). Per item: both Ode to Joy items +0.15; `synth_fast_e_150`
−0.064. The regression was traced to an upstream defect (half-tempo beat tracking makes
beat windows straddle chord changes; with a cleaner bass band, the bass of the previous
chord now wins inside such a window → `A/3`). Fix accepted; baseline updated explicitly;
the beat-tracking defect is tracked as F-3. Lesson recorded: an aggregate "pass" can
contain a per-item regression — always read the item table.

---

# Phase 4 — LLM agent and gateway

## ADR-032 — Agent architecture: a constrained reviewer, own loop over the Messages API

**Context.** The LLM should (a) correct low-confidence recognition errors and (b) explain the
harmony. It must be evaluable (Phase 3), traceable (Phase 5) and cost-controlled.
**Options.** (1) Claude Managed Agents — Anthropic hosts the loop and a sandbox;
(2) the SDK's beta Tool Runner — the SDK drives the loop; (3) our own loop on the Messages
API, every call through our gateway.
**Choice.** (3). The brief's gateway (routing, fallback, retries, rate limits, per-call
cost, prompt versions, and Phase 5 spans per LLM call) must sit in *every* model call.
Managed Agents runs the loop server-side and the Tool Runner calls the client directly, so
both would bypass it. Our tools are local and fast (cached pipeline stages over local
audio), so a hosted sandbox adds nothing.
**Design rules that keep the agent evaluable:**
* **Deterministic first.** Roman numerals, pattern tags, borrowed chords, secondary
  dominants and modulation candidates are computed by code (ADR-037). The LLM explains and
  arbitrates; it never does arithmetic a function can do.
* **Constrained decisions.** For a chord correction the model may only pick the current
  label or one of the recognizer's acoustic alternatives (validated after parsing), so it
  cannot hallucinate a chord the audio doesn't support. The same holds for key choices.
* **Tools return evidence, not answers:** segment pitch-class profile and bass, re-running
  the recognizer on a time range with other settings, beat grid, key scores, transposition.
* **Every decision is logged** with before/after, rationale, model, prompt version and the
  tool calls behind it (ADR-036).
**Trade-offs.** We own the loop (~150 lines) and its edge cases (stop reasons, tool errors,
step limits). In exchange the agent is a pure function of (pipeline output, config, prompt
version), cacheable like any stage and replayable in evals.

## ADR-033 — LLM gateway: providers, routing, fallback, retries, rate limits

**Choice.** `chordscribe/llm/` with a provider protocol (`complete(request, model)`), and:
* **Providers:** `anthropic` (official SDK; the SDK's own retries disabled with
  `max_retries=0` so retry policy lives in one place), `heuristic` (a rule-based policy
  speaking the same protocol — offline runs and the ablation baseline, ADR-038), and
  `scripted` (tests).
* **Tiers and cascade.** `cheap` = Claude Haiku 5.5, `strong` = Claude Opus 5.5 (the
  current default model). Cheap first; escalate the whole review to strong when its output
  is invalid, the model refuses, or its self-reported confidence is below a threshold.
  Recorded per run. The skill guidance we follow notes that the strongest model at *lower
  effort* often beats a cascade (one cache namespace, fewer moving parts) — so the ablation
  includes "strong only" as an arm; the cascade must earn its complexity on cost per
  correct fix, not be assumed.
* **Fallback chains** per tier on errors/timeouts (strong: Opus 5.5 → Sonnet 5.5; cheap:
  Haiku 5.5 → Sonnet 5.5). Refusals on Opus/Sonnet additionally use the API's server-side
  fallback (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`); Haiku has none,
  so a Haiku refusal escalates to the strong tier.
* **Retries:** exponential backoff with full jitter on 429 / ≥500 / connection / timeout,
  honouring `retry-after`; 4xx (bad request, auth) fail fast. Per-call timeout.
* **Rate limiting:** a token bucket per model for requests/min and estimated input
  tokens/min, refunded/charged with the real usage after the call; thread-safe, with an
  injectable clock for tests.
* **API details (current models):** forced `tool_choice` returns 400 on Opus/Sonnet 5.5 →
  `auto` + `strict: true` tools; final answers via structured outputs
  (`output_config.format`); thinking can't be disabled on Opus 5.5 → depth via
  `output_config.effort` (strong: `high`; cheap: `medium`); prompt caching with top-level
  `cache_control` (stable tools + system prefix across loop turns); assistant content is
  appended back unchanged (thinking blocks included).
**Trade-offs.** A cascade adds a second failure mode (cheap model confidently wrong); the
confidence threshold is a tunable measured in the ablation, not a constant we trust.

## ADR-034 — Usage and cost accounting

**Choice.** Every call produces a `CallRecord` (purpose, provider, requested and served
model, prompt id@version+hash, input/output/cache tokens, cost, latency, attempts,
fallbacks, escalation, stop reason, error) appended to a JSONL ledger in the cache dir and
summarized per run (`LLMUsage`: calls, tokens, cost, by model). Costs come from a versioned
price table (`llm/pricing.py`, per-MTok input/output/cache-read; cache writes 1.25× input);
an unknown model logs a warning and records cost `None` rather than a wrong number. The
eval report shows LLM cost per item and per run — an LLM feature's quality number is
meaningless without its cost.

## ADR-035 — Prompt versioning

**Choice.** Prompts are files (`chordscribe/llm/prompts/<id>.md`) with front matter (`id`,
`version`, `description`) and a body. The registry computes a content hash; every call
record and the review stage's cache key carry `id@version#hash`. A committed
`prompts.lock.json` maps id → (version, hash); a unit test fails if a prompt's content
changed without a version bump (or the lock wasn't updated) — so "I tweaked the prompt"
can never silently change eval results under an old version label.
**Trade-offs.** Bumping a version invalidates cached reviews (intended: new prompt, new
results). No templating engine: `string.Template` substitution keeps prompts readable.

## ADR-036 — The correction loop

**What gets reviewed** (deterministic selection, capped per song):
1. chord segments with confidence below `review_threshold` (default 0.6), or whose top
   alternative is within 0.1 of the chosen label;
2. long `N` segments over audio with energy (EVAL_FINDINGS F-5);
3. the key, when the top two key hypotheses are close or relative major/minor (F-4).
**How.** One agent conversation per song: the model sees the chord sheet (time, label,
confidence, alternatives, Roman numerals), the flagged items, and the tools; it may call
tools, then returns a structured `ReviewDecision` list (`keep | replace`, new label from the
allowed candidates, rationale, confidence). Invalid decisions (label not in candidates,
unknown segment) are rejected and logged, never applied.
**Applied** as a new pipeline stage `review` (after `chords`/`key`): output = corrected
chord sequence + key + `Correction` records (before, after, segment times, acoustic
confidence, rationale, model, prompt version, tool calls) + `LLMUsage`. Cached by content
hash + agent config + prompt hash, so evals rerun for free and LLM nondeterminism is
frozen per input until `--refresh`.
**Evaluated** per correction against the reference: *fixed* (wrong → right), *broke*
(right → wrong), *neutral*. Correction precision = fixed / (fixed + broke) is reported next
to the chord metrics and the cost.

## ADR-037 — Harmonic analysis: deterministic core, LLM explanation

**Choice.** `analysis/harmony.py` computes, from the final chords and key:
* Roman numerals (case by quality, `°`/`ø`, figured-bass inversions `6`, `64`, `65`, `43`,
  `42`; chromatic roots as `bVII`, `#IV`), relative to major or natural minor;
* scale-degree digits in the C-pop "简谱" convention (minor keys numbered from the relative
  major, so Am F C G in C/Am reads `6415`), and pattern tags on the deduplicated digit
  string: 4536251, 4536 (royal road), 1564, 6415, 1645, 15634125 (Canon), 6543, 251;
* borrowed chords (bIII, bVI, bVII, iv, ii° in major), secondary dominants (a major/dominant
  chord resolving down a fifth to a chord it is not diatonic to: `V/vi`);
* modulation candidates: sliding-window key estimation over duration-weighted chord pitch
  classes; a sustained, confident window key different from the global key.
The LLM receives this JSON and writes a plain-language explanation (`--explain`, language
configurable, e.g. `zh`). It may disagree, but must cite the evidence; it computes nothing.
**Trade-offs.** Rule-based pattern tagging misses rhythmic and voice-leading nuance — that
is what the explanation is for, grounded so it can't invent chords that aren't there.

## ADR-038 — Ablation design: pipeline vs heuristic vs LLM

**Choice.** Three (to four) arms over the same items, compared pairwise with
`eval-compare` (paired bootstrap, ADR-027):
1. `pipeline` — agent off (the Phase 3 baseline);
2. `heuristic` — the review loop with the rule-based provider (diatonic/key-fit prior over
   the same candidates): the bar the LLM must clear;
3. `llm-cascade` — Haiku 5.5 → Opus 5.5;
4. `llm-strong` — Opus 5.5 only (ADR-033's alternative).
Reported: chord/key deltas with intervals, correction precision, cost per item.
**Why the heuristic arm matters.** If an LLM only matches "prefer the diatonic candidate",
its cost isn't justified; reporting that honestly is the point of an eval-driven project.

## ADR-039 — Simulating the LLM arms without an API: replay provider + blind subagents

**Context.** No API credentials yet, but the ablation (ADR-038) needs LLM-arm numbers.
The obvious shortcut — the developer's own coding assistant answering the review — is
contaminated: that assistant had already seen the reference chords of the evaluated song
earlier in the session (open-book exam).
**Choice.** A `replay` provider: the first run writes the exact request (system prompt, chord
sheet, flagged items, tool descriptions, output schema) plus a tool-context file and stops
with "simulation pending". A **separate subagent with no conversation history** answers it,
instructed to read only the request file and to gather evidence only through
`chordscribe agent-tool <context> <tool> <json>` — the same six tools, same code. Its answer
file is replayed through the normal validation, application and eval; its tool calls are
attributed to each correction. Two subagents simulate the tiers: an Opus-class one
(`sim-opus`, strong) and a Haiku-class one (`sim-haiku`, cheap).
**Trade-offs and honesty notes.**
* It is a *simulation*: a different harness, no tool_use protocol (tools via CLI), no
  token accounting (cost recorded as unknown). It answers "does a model of this class,
  given exactly this information, make good corrections?", not "what does the API cost".
* Blindness is by instruction plus an audit (each subagent reports every file read and
  command run); it can't be enforced by the sandbox.
* n = 1 silver song. The result is an existence proof / direction, not a significant delta.
The provider stays useful later: it also replays *recorded* real API answers for regression
tests without spending money.

## ADR-040 — Chords and key from the full mix; separation only for the melody

**Context.** ADR-006 routed chord/key analysis to Demucs' bass + other stems when separation
is on. EVAL_FINDINGS F-6 measured that this hurts chords on the synthetic suite; the open
question was whether real music behaves the same.
**Evidence (majmin, same pipeline otherwise):**

| Item | bass+other stems | full mix + HPSS |
|---|---|---|
| 美丽的神话, MuseScore render (gold) | 0.412 | **0.639** |
| 美丽的神话, MV recording (silver) | 0.510 | **0.625** |
| synthetic suite, 10 gold items (F-6) | 0.822 | **0.916** |

Every item agrees. Separation still helps the melody (onset F1 0.077 vs 0.011 on the
render), so it stays on — for the melody stage only.
**Choice.** `chords.source = "mixture"` (default) | `"stems"`. Chords and key analyse the
full mix with HPSS removing percussion; the melody stage keeps using the vocal stem.
**Why (hypothesis, consistent with the numbers):** Demucs' "other" stem loses harmonic
content to the vocal stem (pads, piano voicings in the vocal range), while HPSS only removes
drums. A re-test is cheap if a better separator (e.g. a RoFormer model) is adopted.
**Trade-offs.** The release gate cannot protect this choice: CI runs without separation
(ADR-029), so this decision rests on local evaluations — recorded here and in
EVAL_FINDINGS so it can be re-run (`chordscribe eval` with and without
`chords.source = "stems"`). It also outweighs every review-loop gain measured so far.

---

# Phase 5 — Observability

## ADR-041 — Tracing architecture: one trace per job, spans at the choke points

**Context.** We want to see a job end to end: which stages ran (or came from the cache), on
which device, how long each LLM call and tool call took, what it cost, and why a job failed —
without littering stage code with span blocks.
**Choice.** OpenTelemetry (vendor-neutral; Jaeger locally, any OTLP backend later). One trace
per job, rooted at `chordscribe.job`:

```
chordscribe.job                         source sha, config hash, device, agent on/off
├─ stage extract | separate | rhythm | key | chords | melody | review | harmony | quantize | score
│    cache hit/miss, cache key, device, stage version
│  └─ (review) agent.review             flagged, escalated, outcome
│       └─ agent.conversation {tier}
│            ├─ llm chord_review        tier, prompt ref, cost, attempts, fallbacks, degraded
│            │    └─ chat {model}       gen_ai.* per attempt (+ the Anthropic SDK's own span)
│            └─ execute_tool {name}     gen_ai.tool.*, payload refs
└─ ...
eval.run → eval.item                    item id, tags, metrics (links eval rows to traces)
```

Instrumentation lives only at choke points every call passes through — `run_pipeline`,
`StageRunner.run`, `Gateway`, `ToolContext.execute`, the review loop, the eval runner — via a
`@traced` decorator (span name and attributes computed from the call's arguments, result hooks
for attributes known only afterwards, exceptions recorded with ERROR status). Stage classes are
untouched.
**Off by default, zero cost.** Without `--trace`/`CHORDSCRIBE_TRACING`, the OTel API's no-op
provider is used: no exporter, no payload files, negligible overhead.
**Exporter:** OTLP over HTTP (`opentelemetry-exporter-otlp-proto-http`; avoids the heavy grpcio
wheel), endpoint from the standard `OTEL_EXPORTER_OTLP_ENDPOINT`; `console` for debugging.
**Trade-offs.** Decorator span names come from lambdas, slightly less obvious than inline
`with` blocks — the price of keeping 10 stage classes free of tracing code.

## ADR-042 — LLM spans follow the OTel GenAI conventions; coexistence with the SDK's spans

**Choice.** Two levels per model call:
* `llm {purpose}` (logical call through the gateway): `chordscribe.llm.tier`,
  `chordscribe.prompt.ref` (id@version#hash, ADR-035), `chordscribe.llm.cost_usd`,
  `.attempts`, `.fallbacks`, `.served_model`, and `chordscribe.llm.degraded = true` when a
  fallback or retry was needed (used by tail sampling, ADR-045).
* `chat {model}` per provider attempt, GenAI semantic conventions:
  `gen_ai.operation.name=chat`, `gen_ai.provider.name` (anthropic / heuristic / replay),
  `gen_ai.request.model`, `gen_ai.request.max_tokens`, `gen_ai.response.model`,
  `gen_ai.response.id`, `gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens`,
  `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`,
  `gen_ai.usage.cache_write.input_tokens`; errors and retries as status + events.
* Tool calls: `execute_tool {name}` with `gen_ai.operation.name=execute_tool`,
  `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.type=function`.
**Token semantics.** In the conventions (and the Anthropic SDK's spans) `gen_ai.usage.input_tokens`
*includes* cache reads and writes; in the Messages API response `usage.input_tokens` *excludes*
them. Our spans follow the convention (input + cache read + cache write); the ledger (ADR-034)
keeps the API's breakdown.
**Coexistence.** With the Anthropic provider the official SDK also emits a CLIENT span
`anthropic.messages.create` (metadata only by default); it nests under our `chat {model}` span
because the SDK is called inside it. To count tokens from traces, sum **one** source: our
`chat` spans (all providers, including the heuristic and replay ones) **or** the SDK spans
(Anthropic only) — never both. Cost has no convention, hence `chordscribe.llm.cost_usd`.

## ADR-043 — Prompts and outputs live outside spans, referenced by hash

**Context.** "Store large prompts/outputs outside span attributes and reference them." A review
request is ~20 KB (chord sheet + task); backends cap attribute and span sizes, and prompts may
contain material that shouldn't land in a shared trace backend with its own retention.
**Choice.** A content-addressed payload store (`<cache>/payloads/<sha[:2]>/<sha>.json`): request
(system, messages, tools, schema), response (text, tool calls, stop reason), and tool
arguments/results are written there; spans carry `chordscribe.payload.request`,
`chordscribe.payload.response` (relative path; the sha is the file name). Written only when the
span is recording, so tracing off means no files. Identical payloads dedupe. The SDK's own spans
stay in metadata-only content mode.
**Trade-offs.** A trace viewer can't show the prompt inline — one click/`cat` away instead.
Payloads live on the NAS share with the cache (ADR-014) and are pruned with it.

## ADR-044 — Context propagation across the API → RQ worker → GPU worker boundary

**Choice.** W3C Trace Context. The API injects the current context into a plain dict
(`traceparent`, `tracestate`, `baggage`) stored in the RQ job's metadata (JSON); the worker
extracts it and starts its job span as a child (`continued_trace(carrier, name)`, span kind
CONSUMER). The same carrier travels with GPU-queue jobs and their CPU fallback (ADR-015), so a
job that hopped NAS → desktop → NAS is still one trace, with the fallback visible as a span.
Implemented and tested now (simulated JSON boundary); Phase 6 wires it into FastAPI/RQ.
**Trade-offs.** If a job sits in the queue for long, its trace spans the wait: the gap is the
queueing time — useful, not noise.

## ADR-045 — Sampling: keep everything in the app, decide in the collector (tail sampling)

**Context.** Errors and slow jobs are what we debug; most successful traces are redundant.
Head sampling (deciding at the first span) can't know a job will fail later.
**Choice.** The app exports every span (parent-based, always-on). The OTel Collector's
`tail_sampling` processor waits for each trace and keeps it if **any** policy matches:
1. an ERROR span;
2. a slow trace (> 120 s; a 90 s clip with Demucs on the NAS CPU fallback is the slow case);
3. a degraded LLM call (`chordscribe.llm.degraded = true`: retries, fallbacks, escalation);
4. otherwise a probabilistic share (`TRACE_SAMPLE_PERCENT`, 10% on the NAS, 100% in dev).
One collector config (`deploy/otel/collector.yaml`) serves the NAS and the dev compose.
**Trade-offs.** `decision_wait` must exceed the longest job (set to 300 s), so the collector
holds traces in memory that long (`num_traces` bounds it — fine at home-lab volume). Tail
sampling needs all spans of a trace at one collector: true here (the GPU worker exports to the
NAS collector); with several collectors you'd add a trace-ID-aware load-balancing exporter.

---

# Phase 6 — API, dashboard, deployment

## ADR-046 — API and job model: FastAPI, job state as JSON on shared storage, two queue modes

**Choice.**
* FastAPI (typed request/response models from the same pydantic contracts; OpenAPI for free).
  Endpoints: `POST /api/jobs` (multipart upload + options) → 202 with a job id;
  `GET /api/jobs/{id}`; `GET /api/jobs/{id}/files/{name}` (allow-listed names only);
  `GET /api/jobs`; `GET /api/health`; plus the eval endpoints (ADR-048).
* **Job state is a JSON file** (`<storage>/jobs/<id>/job.json`) on the shared storage, written
  atomically. API, NAS workers and the GPU worker all read the same state without a database;
  RQ only moves work. Uploads are content-addressed (`uploads/<sha256>.<ext>`), so re-uploading
  the same clip reuses every cached stage.
* **Two modes, same code:** `CHORDSCRIBE_QUEUE=rq` (Redis + RQ workers — the NAS topology,
  ADR-013) and `inline` (a background thread in the API process — Hugging Face Spaces, local
  dev, tests; no Redis).
* **Limits at the edge (ADR-005):** the API *rejects* clips longer than `max_duration_s`
  (default 90 s, configurable) unless the request picks a window with `start_s`; upload size
  cap; extension allow-list; job ids are random hex; downloads are allow-listed by name.
* Each job carries the W3C trace context from the request (ADR-044): one trace from HTTP
  request to the last stage, across processes and machines.
**Trade-offs.** File-based state means "list jobs" scans a directory — fine for a home lab;
a multi-tenant service would put job metadata in Postgres. No auth: the API is LAN-only
(ADR-016); a public deployment (HF Space) is single-user demo scope.

## ADR-047 — GPU stages via cache warming, with the pickup-timeout fallback

**Context.** ADR-013/015 route GPU-preferring stages (Demucs) to the desktop GPU worker, with
a CPU fallback on the NAS when no GPU worker picks the job up in time.
**Options.** (a) Remote stage execution: serialize a stage call, run it remotely, ship the
output back; (b) warm the shared content-addressed cache remotely.
**Choice.** (b). The orchestrating job (NAS, `default` queue) enqueues `warm_gpu_stages`
(extract + separate) on the `gpu` queue; the GPU worker computes them **into the shared
cache**; then the orchestrator runs the normal pipeline, which gets cache hits for those
stages. The fallback is exactly ADR-015: no live GPU worker → `cpu_fallback` immediately;
still `queued` after `gpu_pickup_timeout_s` → cancel → `cpu_fallback`; already `started` →
wait (never run twice); GPU job failed → one CPU retry. The cache's producer metadata
(Phase 1) shows in `analysis.json` and the trace which device really ran `separate`.
**Trade-offs.** No new protocol: the cache key *is* the contract, and a stage computed by
either machine is reused by both. The orchestrator blocks a `default` worker while waiting —
two default workers on the NAS keep the API responsive at home-lab volume.

## ADR-048 — Eval-review dashboard: React + TypeScript (Vite), served by the API

**Choice.** `dashboard/` — Vite + React + TypeScript, no UI framework and no router package
(a 20-line hash router; fewer dependencies to explain). Views: runs list; run detail (slices
+ items); compare two runs (paired deltas, per-item deltas); item drill-down with a chord
timeline (reference vs prediction vs pre-review chords) and audio playback synced to the
timeline (local files only, served by the API from `--audio-dir`s or regenerated recipes);
LLM corrections with accept/reject review; and a simple upload page for the demo.
* Data comes from the eval history (SQLite, ADR-028) and report JSONs; each `ItemResult` now
  also stores its predicted (and pre-review) chord segments and its corrections, so the
  timeline needs no pipeline re-run. The committed baseline strips those to stay small.
* Correction reviews (accept / reject + note) go into a `correction_reviews` table next to the
  runs: human verdicts on LLM corrections — the seed of a labelled set for judging the
  correction loop beyond the reference labels.
* Production: the API serves `dashboard/dist` at `/`, so one container is the whole app.
**Trade-offs.** Hand-rolled routing and tables instead of a component library: less polish,
nothing to learn. The dashboard is read-mostly; only reviews and uploads write.

## ADR-049 — Container images: one Dockerfile, three targets

**Choice.** Multi-stage `Dockerfile`:
* `dashboard` (node) builds the static UI;
* `cpu` — core install (no torch), API + workers, dashboard included: the NAS `api`/`worker`
  image and the Hugging Face Space image;
* `cpu-models` — `cpu` + Demucs/CREPE with **CPU-only** torch wheels (the NAS
  `worker-cpu-fallback`); the lockfile pins CUDA wheels for Linux, so this target installs
  torch from the PyTorch CPU index instead (~1 GB smaller than CUDA wheels);
* `gpu` — core + `separation`/`crepe` extras from the lockfile (CUDA 12.8 wheels bundle the
  CUDA runtime; the host only needs the NVIDIA driver + container toolkit).
Non-root user (uid 1000), `uv sync --frozen` for reproducibility, healthcheck on
`/api/health` (disabled for workers in compose). `cpu` is the **last** stage, so a plain
`docker build .` (and Hugging Face Spaces, which cannot pass `--target`) gets it; it sets
`CHORDSCRIBE_CONFIG=deploy/config/light.toml` (passthrough separation, pYIN, no PDF) so one
`docker run` is a working demo without torch. The NAS compose clears that variable to get the
full defaults, whose Demucs stage is served by the GPU worker's cache warming (ADR-047).
Measured: `cpu` image 1.88 GB (numba/scipy/music21, no torch); `gpu` image 16.1 GB (CUDA 12.8
wheels incl. cuDNN/cuBLAS), verified `torch.cuda.is_available()` on the RTX 5080.
**Trade-offs.** The `cpu-models` target deviates from the lockfile for torch (documented,
version pinned in the Dockerfile); the alternative — a second lockfile — is more to maintain.

## ADR-050 — Hosting options

* **Hugging Face Spaces (demo):** Docker Space, `cpu` image (`app_port: 8000` in the Space card), `inline` mode, clips
  ≤ 60 s, separation `passthrough` by default (free CPU: 2 vCPU) — chords come from the full
  mix anyway (ADR-040); melody quality suffers without Demucs. Ephemeral storage: the cache
  is rebuilt after restarts. Rule-based review by default (no API key in a public Space;
  with an `ANTHROPIC_API_KEY` secret, the LLM arm works).
* **Home lab (primary):** NAS + desktop GPU worker, ADR-013…016, `deploy/`.
* **Cloud GPU:** the `gpu` image on any container GPU host (a GPU Space, Runpod, Modal…) as
  the `gpu` queue worker against a reachable Redis — the same topology with the desktop
  replaced; or a single-container GPU Space in `inline` mode for a self-contained demo.

## ADR-051 — Published image and a one-command compose file

**Choice.** The root `docker-compose.yml` runs the `cpu` image as a single service. CI publishes
that image to `ghcr.io/goagain/chordscribe` (`latest` and `sha-<commit>`), in a job that
`needs` the tests, the eval gate and the dashboard checks, and that first runs
`deploy/smoke.sh` (upload → poll → download) against the exact image it pushes. So a commit
that regresses the evals never becomes an image.
**Why GHCR.** The workflow's own `GITHUB_TOKEN` can push; there is no extra account or secret.
**Safe defaults.** The port binds to 127.0.0.1 because the API has no authentication.
**Trade-offs.** Only `cpu`, only linux/amd64. `gpu` is 16 GB and is built on the machine that
uses it, as is `cpu-models` (`deploy/`). Every push to `main` moves `latest`; pin a `sha-` tag
(`CHORDSCRIBE_TAG`) for a stable deployment.

## ADR-052 — The default compose file only pulls; building is opt-in

**Problem.** The first Portainer deployment on the NAS crashed with `PermissionError:
/app/chordscribe/__init__.py`. The compose file had both `image:` and `build:`, so Portainer built
its own image from its git checkout. Those files were readable by root only, `COPY` kept the
modes, and the app runs as uid 1000. The published image was fine.
**Choice.** `docker-compose.yml` has no `build:`; `docker-compose.build.yml` adds it for local
builds and CI. The Dockerfile also runs `chmod -R a+rX /app`, so an image no longer depends on
the umask of whoever checked out the code.
**Trade-offs.** Local builds need two `-f` flags. The `chmod` adds one small layer.
