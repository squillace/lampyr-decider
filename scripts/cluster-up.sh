#!/usr/bin/env bash
# Create a local k3d cluster and install the Lampyr platform into it.
# Requires: Linux/amd64, writable /dev/kvm, Docker with Buildx, kubectl, and `ly` on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."   # the repo root is the Lampyr Workspace

NAME="${LAMPYR_CLUSTER:-lampyr-decider}"   # DNS label, at most 32 characters

command -v ly >/dev/null || { echo "ly not found on PATH; see README (Install the Lampyr CLI)" >&2; exit 1; }
[ -w /dev/kvm ] || { echo "/dev/kvm is not writable by $(id -un); Lampyr needs KVM" >&2; exit 1; }

ly doctor
ly cluster install --provider k3d --name "$NAME" --provider-config k3d.yaml --allow-docker
ly cluster health --context "k3d-$NAME"
