# Observability

Design rationale: `DECISIONS.md` ADR-041 … ADR-045. This page is the how-to.

## Run it locally

```powershell
docker compose -f deploy/dev/docker-compose.yml up -d        # OTel Collector + Jaeger on localhost
$env:OTEL_EXPORTER_OTLP_ENDPOINT = "http://127.0.0.1:4318"
uv run chordscribe --trace otlp run song.wav --out out/song --agent --llm-provider heuristic
# Jaeger UI: http://localhost:16686  -> service "chordscribe"
```

`--trace console` prints spans to the terminal instead; no flag (or `CHORDSCRIBE_TRACING=none`)
means tracing is off with no overhead and no payload files. The NAS and GPU-worker compose files
set `CHORDSCRIBE_TRACING=otlp` and point at the NAS collector.

## What a trace looks like

One trace per job (a real one, 17 spans, from `jaeger /api/traces`):

```
chordscribe.job                       9.8 s   source sha, config hash, device, agent on/off
├─ stage extract                      0.2 s   chordscribe.cache.hit / .key / stage.device / .version
├─ stage separate
├─ stage rhythm                       4.1 s   <- the bottleneck without cache
├─ stage key, stage chords, stage melody
├─ stage review
│  └─ agent.review                            flagged, key_flagged, escalated, outcome
│     └─ agent.conversation cheap             steps, tool_calls, served_model
│        ├─ llm chord_review                  tier, prompt ref, cost, attempts, fallbacks, degraded
│        │  └─ chat <model>                   gen_ai.* (one per attempt; errors + retry events)
│        │     └─ anthropic.messages.create   (Anthropic SDK's own CLIENT span, real API only)
│        └─ execute_tool segment_profile      gen_ai.tool.name / .call.id, payload refs
├─ stage harmony
│  └─ llm explain_harmony → chat <model>
├─ stage quantize
└─ stage score
```

Evals add `eval.run` → `eval.item` spans (item id, tags, every metric as
`chordscribe.eval.metric.*`), so a bad eval row leads straight to its pipeline trace.
Jobs from the API (Phase 6) form a single trace across processes:

```
POST /api/jobs                       FastAPI's own SERVER span (built into FastAPI 0.165)
└─ api.create_job                    job id, filename, duration; carrier stored in job.json
   └─ worker.job                     (RQ worker, continued_trace) chordscribe.job.id,
      │                              chordscribe.gpu.route = gpu | cpu_fallback (…) + gpu_fallback event
      ├─ worker.gpu_stages           (GPU worker on the desktop, or the NAS fallback worker)
      │  └─ stage extract, stage separate (chordscribe.device = cuda | cpu)
      └─ chordscribe.job → stage …   (cache hits for the warmed stages)
```

Status polls (`GET /api/jobs/<id>`) also create small FastAPI SERVER traces. They are cheap
and the collector's tail sampling keeps only a sample of fast, error-free traces (ADR-045).

## Attribute reference

| Span | Attributes |
|---|---|
| `chordscribe.job` | `chordscribe.source.name`, `.source.sha256`, `.config.hash`, `.device`, `.cache.hits`, `.stages`, `.key`, `.chords.segments`, `.review.corrections`, `.llm.cost_usd`, `.agent.enabled`, `.separation` |
| `stage <name>` | `chordscribe.stage.name`, `.stage.version`, `.stage.resource`, `.stage.device`, `.cache.hit`, `.cache.key` |
| `llm <purpose>` | `chordscribe.llm.purpose`, `.llm.tier`, `.prompt.ref`, `.llm.served_model`, `.llm.cost_usd`, `.llm.attempts`, `.llm.fallbacks`, `.llm.degraded`, `gen_ai.provider.name`, `gen_ai.response.finish_reasons` |
| `chat <model>` | `gen_ai.operation.name=chat`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.request.max_tokens`, `gen_ai.response.model`, `gen_ai.response.id`, `gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_write.input_tokens`, `chordscribe.llm.cost_usd`, `.llm.attempt`, `.llm.effort`, `.prompt.ref`, `.payload.request`, `.payload.response`, `error.type`; events `rate_limited`, `retry_scheduled`, `exception` |
| `execute_tool <name>` | `gen_ai.operation.name=execute_tool`, `gen_ai.tool.name`, `gen_ai.tool.type=function`, `gen_ai.tool.call.id`, `chordscribe.payload.tool_arguments`, `.payload.tool_result` |

**Counting tokens from traces.** `gen_ai.usage.input_tokens` follows the OTel convention and
*includes* cache reads and writes (the Messages API's `usage.input_tokens` excludes them — the
ledger `llm_calls.jsonl` keeps that breakdown). Sum **either** our `chat` spans (all providers)
**or** the SDK's `anthropic.messages.create` spans (Anthropic only), never both.

## Prompts and outputs

Spans never carry prompts or model output. `chordscribe.payload.*` attributes hold a path
relative to the cache root, e.g. `payloads/b8/b8010….json`; the file name is the content's
sha256 (identical payloads are stored once). Read it with
`cat .cache/chordscribe/payloads/b8/b8010….json`. The Anthropic SDK's spans stay in metadata-only
mode. (With API credentials, Anthropic's *server-side* API tracing can add the API's own spans
under the SDK span — configured in the Console or Admin API; optional.)

## Sampling (collector)

`deploy/otel/collector.yaml`, shared by the NAS and dev stacks. The app sends every span; the
collector keeps a trace if **any** policy matches:

| Policy | Keeps |
|---|---|
| `keep-errors` | any span with status ERROR (failed stage, failed LLM attempt, refusal, tool error) |
| `keep-slow-jobs` | traces longer than 120 s |
| `keep-degraded-llm-calls` | `chordscribe.llm.degraded = true` (retries, fallbacks) |
| `sample-the-rest` | `TRACE_SAMPLE_PERCENT` of everything else (NAS 10, dev 100) |

`TRACE_DECISION_WAIT` (NAS 300 s, dev 10 s) must exceed the longest job, because the root span
arrives last. Verified locally with the share set to 0: a successful job was dropped, a failing
job (non-audio input) was kept with its two ERROR spans.
