#!/usr/bin/env bash
# End-to-end check of the running root compose stack: upload -> poll -> download -> dashboard.
#   docker compose up -d && bash deploy/smoke.sh
set -euo pipefail
URL=${URL:-http://127.0.0.1:8000}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
get() { python3 -c "import json,sys; print(json.load(sys.stdin).get('$1') or '')" 2>/dev/null \
        || docker compose exec -T app python -c "import json,sys; print(json.load(sys.stdin).get('$1') or '')"; }

for _ in $(seq 60); do curl -sf "$URL/api/health" >/dev/null && break; sleep 1; done
curl -sf "$URL/api/health"; echo
curl -sf "$URL/" | grep '<div id="root">' >/dev/null
echo "dashboard ok"

# Royalty-free test clip, rendered inside the container.
docker compose exec -T app sh -c 'chordscribe demo-audio /tmp/demo.wav >/dev/null && cat /tmp/demo.wav' > "$tmp/demo.wav"
id=$(curl -sf -F "file=@$tmp/demo.wav" -F 'options={"agent":true,"explain":true}' "$URL/api/jobs" | get id)
status=queued
for _ in $(seq 120); do
  status=$(curl -sf "$URL/api/jobs/$id" | get status)
  case "$status" in done|failed) break ;; esac
  sleep 2
done
echo "job $id: $status"
if [ "$status" != done ]; then curl -s "$URL/api/jobs/$id"; exit 1; fi
curl -sf "$URL/api/jobs/$id/files/score.musicxml" | grep "<score-partwise" >/dev/null
echo "musicxml ok"
