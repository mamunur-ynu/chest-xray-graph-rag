#!/usr/bin/env bash
# Run once on your Mac, inside this folder:  bash PUSH_TO_GITHUB.sh
# Needs the GitHub CLI logged in (gh auth login). Creates a PUBLIC repo, pushes, turns on GitHub Pages.
set -euo pipefail
REPO="${1:-chest-xray-graph-rag}"
[ -d .git ] || { git init -b main; git add -A; git commit -m "Final project: Agentic Graph-RAG chest X-ray"; }
gh repo create "$REPO" --public --source=. --remote=origin --push
USER_NAME="$(gh api user --jq .login)"
gh api -X POST "repos/$USER_NAME/$REPO/pages" -f build_type=workflow || true
echo "Repo : https://github.com/$USER_NAME/$REPO"
echo "Site : https://$USER_NAME.github.io/$REPO/  (live after the first Pages run, about 1 minute)"
