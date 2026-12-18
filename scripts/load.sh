#!/usr/bin/env bash
# Load-test POST /v1/systemone with hey (https://github.com/rakyll/hey).
# Usage: scripts/load.sh URL [BODY_JSON]
#   URL   e.g. https://decider.default.localhost:PORT (k3d) or http://localhost:8080 (run-local)
# Tunables (env): N=total requests (default 504), C=concurrency (8), Q=QPS per worker (0 = unlimited),
#                 Z=duration such as 60s (overrides N), KEEPALIVE=0 to open a new connection per request.
set -euo pipefail
cd "$(dirname "$0")/.."

URL="${1:?usage: $0 URL [BODY_JSON]}"
URL="${URL%/}"
BODY="${2:-examples/ticket-routing.json}"
N="${N:-504}"; C="${C:-8}"; Q="${Q:-0}"; Z="${Z:-}"
command -v hey >/dev/null || { echo "hey not found: go install github.com/rakyll/hey@latest" >&2; exit 1; }
[[ "$C" =~ ^[1-9][0-9]*$ ]] || { echo "C must be a positive integer" >&2; exit 2; }
if [[ -z "$Z" ]] && { [[ ! "$N" =~ ^[1-9][0-9]*$ ]] || (( N < C || N % C != 0 )); }; then
  echo "N must be a positive multiple of C: hey drops remainder requests (N=$N, C=$C)" >&2
  exit 2
fi

AUTH=()
[ -n "${DECIDER_API_KEY:-}" ] && AUTH=(-H "Authorization: Bearer ${DECIDER_API_KEY}")

# Go's resolver may not resolve *.localhost. Dial loopback but keep the ingress Host.
HEY_URL="$URL"
HEY_HOST=()
if [[ "$URL" =~ ^(https?://)([^/:]+\.localhost)(:[0-9]+)?(/.*)?$ ]]; then
  HEY_HOST=(-host "${BASH_REMATCH[2]}${BASH_REMATCH[3]}")
  HEY_URL="${BASH_REMATCH[1]}127.0.0.1${BASH_REMATCH[3]}${BASH_REMATCH[4]}"
fi

# Warm-up: the first request on a fiber loads the model. Do it outside the measurement so the
# histogram shows steady state (set WARMUP=0 to measure cold starts instead).
warm_up() {
  local result
  result=$(curl -ksS --max-time 30 -o /dev/null -w '%{http_code} %{time_total}s' "${AUTH[@]}" \
    -H 'content-type: application/json' --data @"$BODY" "$URL/v1/systemone") || return
  printf 'warm-up %s\n' "$result"
  [[ "$result" == '200 '* ]]
}

if [ "${WARMUP:-1}" = 1 ]; then
  pids=()
  for _ in $(seq "$C"); do
    warm_up &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  if (( failed )); then
    echo "Warm-up failed; refusing to benchmark an unhealthy endpoint" >&2
    exit 1
  fi
fi

ARGS=(-c "$C" -q "$Q" -t 30 -m POST -T application/json -D "$BODY" -disable-redirects "${AUTH[@]}" "${HEY_HOST[@]}")
if [ -n "$Z" ]; then
  ARGS+=(-z "$Z")
  expected=0
else
  ARGS+=(-n "$N")
  expected="$N"
fi
[ "${KEEPALIVE:-1}" = 0 ] && ARGS+=(-disable-keepalive)

# hey skips TLS verification, so the k3d self-signed certificate is fine.
report=$(hey "${ARGS[@]}" "$HEY_URL/v1/systemone")
printf '%s\n' "$report"
# hey exits zero even when every request fails.
if ! awk -v expected="$expected" '
  /^Status code distribution:/ { status = 1; next }
  /^Error distribution:/ { status = 0; failed = 1 }
  status && $1 == "[200]" { ok += $2 }
  status && $1 ~ /^\[[0-9]+\]$/ && $1 != "[200]" { failed = 1 }
  END { exit (failed || !ok || (expected && ok != expected)) }
' <<< "$report"; then
  echo "Load test failed: not all requests returned HTTP 200" >&2
  exit 1
fi
