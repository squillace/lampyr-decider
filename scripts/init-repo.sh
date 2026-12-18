#!/usr/bin/env bash
# One-time repository setup: .gitignore, executable scripts, git init and first commit.
# (The tool that generated this repo cannot create dotfiles or run git.)
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f .gitignore ]; then
  cat > .gitignore <<'EOF'
# Lampyr machine state (build output, artifacts, runtime data)
.lampyr/
# Locally downloaded model (the rootfs build fetches its own pinned copy)
models/
# Python
__pycache__/
*.pyc
.pytest_cache/
.venv/
EOF
fi

chmod +x scripts/*.sh services/decider/tools/fetch_model.py

if [ ! -d .git ]; then
  git init -b main
fi
git add -A
if git diff --cached --quiet; then
  echo "nothing to commit"
else
  git commit -m "Initial commit: CPU decider model served as a Lampyr Service on k3d"
fi
