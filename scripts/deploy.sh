#!/usr/bin/env bash
# Build the decider rootfs + Hyperlight snapshot and deploy it as a Lampyr Service on k3d.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME="${LAMPYR_CLUSTER:-lampyr-decider}"
REGISTRY_PORT="$(sed -n 's/^registryPort:[[:space:]]*\([0-9]*\).*/\1/p' k3d.yaml)"
REGISTRY_PORT="${REGISTRY_PORT:-5002}"
# Revisions are immutable, so every deploy gets a new tag unless TAG is set.
TAG="${TAG:-v$(date +%Y%m%d%H%M%S)}"
IMAGE="localhost:${REGISTRY_PORT}/decider:${TAG}"

# The snapshot is CPU-vendor specific; building locally is fine because k3d runs on this host.
ly build services/decider
ly deploy --context "k3d-$NAME" --image "$IMAGE" services/decider

echo
echo "Deployed $IMAGE. Use the URL printed above, for example:"
echo "  bash scripts/smoke.sh https://decider.default.localhost:<PRINTED_PORT>"
