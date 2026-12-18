#!/usr/bin/env bash
# Send the example System One requests to the decider and print the answers.
# Usage: scripts/smoke.sh URL   e.g. https://decider.default.localhost:PORT (k3d), http://localhost:8080 (run-local)
set -euo pipefail
cd "$(dirname "$0")/.."

URL="${1:-${DECIDER_URL:-}}"
[ -n "$URL" ] || { echo "usage: $0 URL" >&2; exit 2; }
AUTH=()
[ -n "${DECIDER_API_KEY:-}" ] && AUTH=(-H "Authorization: Bearer ${DECIDER_API_KEY}")

# -k: the k3d ingress uses a local self-signed certificate.
curl -ksSf "$URL/healthz"; echo
for request in examples/*.json; do
  echo "== $request"
  curl -ksSf "${AUTH[@]}" -H 'content-type: application/json' --data @"$request" "$URL/v1/systemone" \
    | { command -v jq >/dev/null && jq . || cat; }
  echo
done
