# Deployment (home lab)

Rationale: `docs/DECISIONS.md` ADR-013 (topology), ADR-014 (storage), ADR-015 (GPU timeout →
CPU fallback), ADR-016 (Redis security).

```
                         LAN only
 ┌──────────── NAS (8845HS, CPU) ─────────┐         ┌──── Desktop (RTX 5080) ────┐
 │ api · worker(default)                  │  Redis  │ gpu-worker  (queue: gpu)   │
 │ worker-cpu-fallback(cpu_fallback)      │◄───────►│                            │
 │ redis · otel-collector · jaeger        │  SMB    │ /data = //NAS/chordscribe  │
 │ [minio]  /data = local share dir       │◄───────►│ (cifs volume in container) │
 └────────────────────────────────────────┘         └────────────────────────────┘
```

| File | Runs on | What |
|---|---|---|
| `nas/docker-compose.yml` | NAS | `redis`, `otel-collector`, `jaeger`; `--profile app`: `api`, 2× `worker` (queue `default`), `worker-cpu-fallback` (queue `cpu_fallback`); `--profile minio` |
| `gpu-worker/docker-compose.yml` | Desktop | `gpu-worker` (queue `gpu`, CUDA image) |
| `config/light.toml` | any | light pipeline baked into the default `cpu` image |
| `spaces/README.md` | — | Hugging Face Spaces and other GPU hosting options |

Images come from the root `Dockerfile` (ADR-049): `cpu` (default), `cpu-models`, `gpu`.
A job's path: `api` writes the upload and `job.json` to `/data` and enqueues `run_job` on
`default` → the `worker` sends `warm_gpu_stages` to `gpu` and waits up to
`CHORDSCRIBE_GPU_PICKUP_TIMEOUT_S` for a GPU worker to start it, else re-enqueues it on
`cpu_fallback` (ADR-015/047) → then runs the pipeline, getting cache hits for the warmed stages.

## Light version with Portainer (one container, no GPU)
**Stacks → Add stack → Repository**: URL `https://github.com/goagain/ChordScribe`, reference
`refs/heads/main`, compose path `docker-compose.yml`, environment variable
`BIND_ADDR=<NAS_LAN_IP>` (the default is localhost only). It pulls the published image. To
update, use **Pull and redeploy** with image re-pull enabled. The API has no login: LAN only.

## One-time setup (full version)
1. On the NAS, create a share `chordscribe` backed by `CHORDSCRIBE_DATA_DIR`, with a dedicated
   SMB user that has read/write on that share only.
2. NAS firewall: allow TCP 6379 (Redis), 445 (SMB) and 4318 (OTLP/HTTP) **only from the desktop's
   IP**. Never port-forward these on the router.
3. NAS: `cd deploy/nas && cp .env.example .env`, set a strong `REDIS_PASSWORD`,
   `sudo chown -R 1000:1000 $CHORDSCRIBE_DATA_DIR` (the images run as uid 1000), then
   `docker compose --profile app up -d --build`. Dashboard: `http://<NAS_LAN_IP>:8000`.
4. Desktop: `cd deploy/gpu-worker && cp .env.example .env` (same password),
   `docker compose up -d --build`. `GET /api/health` on the NAS then reports `gpu_workers: 1`.

Verify Redis auth from the desktop:

```powershell
docker run --rm redis:7.4-alpine redis-cli -h <NAS_LAN_IP> --user chordscribe --pass <password> ping
```

The `default` user is disabled, so an unauthenticated `redis-cli -h <NAS_LAN_IP> ping` must fail.
