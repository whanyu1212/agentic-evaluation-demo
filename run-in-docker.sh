#!/usr/bin/env bash
# Run the CodeAct ML eval inside a container, so the agent's self-authored code
# is confined to the container filesystem (no access to your home dir / ~/.ssh).
#
# Usage:
#   ./run-in-docker.sh                # build (if needed) + run the full eval
#   ./run-in-docker.sh --build        # force a rebuild first
#   ./run-in-docker.sh agent t01      # run one task via the agent smoke path
#
# Credentials: read from .env at run time and passed as env vars into the
# container. They are NEVER baked into the image (.env is in .dockerignore).
# Required in .env:  ANTHROPIC_API_KEY, and either KAGGLE_API_TOKEN or
# KAGGLE_USERNAME + KAGGLE_KEY.

set -euo pipefail
cd "$(dirname "$0")"

IMAGE="agentic-eval-demo"
RESULTS_DIR="$PWD/eval"   # only outputs.jsonl is mounted back out (see below)

if [[ ! -f .env ]]; then
  echo "ERROR: .env not found. Add Claude auth + Kaggle creds first." >&2
  exit 1
fi

# The claude CLI inside the container needs ONE of these to authenticate:
#   - CLAUDE_CODE_OAUTH_TOKEN  — subscription-backed token from `claude setup-token`
#                                (uses your Claude Code credits; no API balance), OR
#   - ANTHROPIC_API_KEY        — pay-as-you-go API key (needs a funded API balance).
# Prefer the OAuth token if present.
if ! grep -qE '^(CLAUDE_CODE_OAUTH_TOKEN|ANTHROPIC_API_KEY)=.+' .env; then
  echo "ERROR: no Claude auth in .env." >&2
  echo "       Add either CLAUDE_CODE_OAUTH_TOKEN=... (run 'claude setup-token' — uses" >&2
  echo "       your subscription) or ANTHROPIC_API_KEY=... (a funded API key)." >&2
  exit 1
fi

if [[ "${1:-}" == "--build" ]]; then
  shift
  docker build -t "$IMAGE" .
elif ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" .
fi

# What command to run inside the container.
#
# Scoring must run INSIDE the container: the scorer reads the held-out labels the
# fetch gate stashes in eval/.labels/ at run time, which only exist in the
# container FS. So the default flow runs the eval AND the scorer in one shot and
# leaves both outputs.jsonl and a score.json on the mounted results.
if [[ "${1:-}" == "agent" ]]; then
  # One-task smoke: just run the agent; its predictions land in a temp workdir.
  CMD=(uv run agent/agent.py "${2:-t01}")
else
  # Full eval + score, in-container (where the labels live).
  CMD=(sh -c "uv run eval/run.py && uv run eval/score_numeric.py | tee /work/eval/results/score.json")
fi

# Run confined:
#   --env-file        only the creds in .env enter the container (not your shell).
#   -v eval/results   mount a dedicated results dir back to the host so the agent
#                     can write outputs.jsonl + score.json there, but NOWHERE else
#                     in your source tree (source is baked into the image).
#   (network is left ON — the agent needs Kaggle + Anthropic; the FS is confined.)
mkdir -p "$RESULTS_DIR/results"
docker run --rm \
  --env-file .env \
  -v "$RESULTS_DIR/results:/work/eval/results" \
  -e OUTPUTS_PATH=/work/eval/results/outputs.jsonl \
  "$IMAGE" "${CMD[@]}"

echo
echo "Done. Results in eval/results/ (outputs.jsonl + score.json)."
