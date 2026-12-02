# Hosting: Hugging Face Spaces and GPU options

Rationale: `docs/DECISIONS.md` ADR-049 (images) and ADR-050 (hosting).

## Hugging Face Space (free CPU, short clips)

The default image (`cpu`, the last Dockerfile stage) is a complete one-container app: API,
inline job runner, dashboard and the light pipeline (`deploy/config/light.toml`).

1. Create a **Docker** Space and push this repository to it (it contains no audio, so it is safe to
   publish; the eval dashboard works without audio, and playback is disabled for items whose
   audio isn't on the server).
2. Put this card at the top of the Space's `README.md`:

   ```yaml
   ---
   title: ChordScribe
   sdk: docker
   app_port: 8000
   ---
   ```

3. Space **Variables** (Settings → Variables and secrets):

   | Variable | Value | Why |
   |---|---|---|
   | `CHORDSCRIBE_MAX_DURATION_S` | `60` | 2 free vCPUs; keeps a job well under a minute |
   | `CHORDSCRIBE_MAX_UPLOAD_MB` | `50` | |
   | `CHORDSCRIBE_LLM_PROVIDER` | `heuristic` (default) | no API key in a public demo |

   Optional **secret** `ANTHROPIC_API_KEY` plus `CHORDSCRIBE_LLM_PROVIDER=anthropic` switches
   the review loop to Claude. Every visitor's upload then costs money, so keep the clip limit
   low (the cost ledger shows the spend per job).
4. Storage on a free Space is ephemeral: jobs, the stage cache and the eval history
   (`/data/evals/history.sqlite`) are lost on restart. To show eval runs, add a persistent
   storage volume mounted at `/data` and copy a `history.sqlite` there, or run
   `chordscribe eval` inside the Space once.

Local equivalent:

```powershell
docker build -t chordscribe:cpu .
```
```powershell
docker run --rm -p 8000:8000 -e CHORDSCRIBE_MAX_DURATION_S=60 chordscribe:cpu
```

## GPU options

| Option | How | Notes |
|---|---|---|
| **Home lab (primary)** | NAS stack + desktop `gpu-worker` (`deploy/nas`, `deploy/gpu-worker`) | GPU stages warm the shared cache; CPU fallback after `CHORDSCRIBE_GPU_PICKUP_TIMEOUT_S` |
| **Single GPU container** | `docker build --target gpu -t chordscribe:gpu .` then `docker run --gpus all -p 8000:8000 -e CHORDSCRIBE_CONFIG= chordscribe:gpu` | inline mode, full pipeline (Demucs + CREPE) in one process; also the shape of a GPU Space |
| **Cloud GPU worker** | run the `gpu` image with `python -m chordscribe.api.worker --queues gpu` against a reachable Redis + shared storage (S3/MinIO-backed mount) | same topology as the home lab with the desktop swapped out; put Redis behind a VPN/tunnel, never on the public internet (ADR-016) |

The `gpu` image needs the NVIDIA driver and the NVIDIA container toolkit on the host. The
CUDA 12.8 wheels bundle the CUDA runtime and support RTX 50xx (sm_120).
`CHORDSCRIBE_CONFIG=` (empty) selects the full defaults instead of the light config.
