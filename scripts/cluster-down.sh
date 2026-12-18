#!/usr/bin/env bash
# Remove the k3d installation: cluster, tools container, image volume, registry and network.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME="${LAMPYR_CLUSTER:-lampyr-decider}"
ly cluster uninstall --provider k3d --name "$NAME" --delete-cluster
