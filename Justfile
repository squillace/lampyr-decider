# lampyr-decider tasks. Requires `just`; every recipe is a thin wrapper over scripts/ so plain bash works too.

cluster := env_var_or_default("LAMPYR_CLUSTER", "lampyr-decider")

default:
    @just --list

# Write .gitignore, make scripts executable, git init and commit (run once).
init:
    bash scripts/init-repo.sh

# Unit tests for the System One request layer (no model or cluster needed).
test:
    python3 -m pytest -q services/decider/tests

# Download the pinned model into ./models/decider for running outside Lampyr.
model:
    python3 services/decider/tools/fetch_model.py --out models/decider

# Run the service as a plain Python process on :8080 using a local virtual environment.
run-local: model
    test -x .venv/bin/python || python3 -m venv .venv
    .venv/bin/python -m pip install -r services/decider/requirements.txt
    cd services/decider && DECIDER_MODEL_DIR=../../models/decider ../../.venv/bin/python server.py

# Run the workspace in local Hyperlight micro-VMs, no Kubernetes (`ly dev`).
dev:
    ly dev .

# Create the k3d cluster and install the Lampyr platform.
cluster-up:
    LAMPYR_CLUSTER={{cluster}} bash scripts/cluster-up.sh

# Build the rootfs and snapshot, then deploy the decider service to k3d.
deploy:
    LAMPYR_CLUSTER={{cluster}} bash scripts/deploy.sh

# Send the example requests to a deployed or local URL: just smoke https://decider.default.localhost:PORT
smoke url:
    bash scripts/smoke.sh {{url}}

# Load-test POST /v1/systemone with hey: just load https://decider.default.localhost:PORT
load url:
    bash scripts/load.sh {{quote(url)}}

# Remove the cluster, its registry and network.
cluster-down:
    LAMPYR_CLUSTER={{cluster}} bash scripts/cluster-down.sh
