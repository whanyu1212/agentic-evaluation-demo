# Sandbox for the CodeAct ML eval.
#
# Why a container: the agent-under-test executes its OWN shell + Python each turn
# (ALLOWED_TOOLS=["Bash"]). Unsandboxed, that code runs as your user with full
# filesystem + network access and the Kaggle/Anthropic creds in its environment.
# Running it inside this container confines the agent's Bash to the container FS
# (it cannot see your home dir, ~/.ssh, etc.) while still allowing the network it
# needs to fetch from Kaggle and to reach the Anthropic API.
#
# Two runtimes on purpose:
#   - Python  — runs the eval harness + the ML libraries the agent's code imports.
#   - Node    — runs the `claude` CLI that the Claude Agent SDK spawns to BE the
#               agent. Installed as the npm package @anthropic-ai/claude-code.
#
# Layer order is cache-friendly: rarely-changing layers (node, CLI, deps) come
# before the source, so editing agent/agent.py rebuilds in seconds.

FROM python:3.12-slim

# --- System deps: Node (for the claude CLI) + git/curl (uv, kaggle, general) ---
# libgomp1 is the OpenMP runtime (libgomp.so.1) that xgboost AND lightgbm load at
# import time; without it the agent's `import lightgbm` dies with
# "libgomp.so.1: cannot open shared object file" (seen in early t04 traces).
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates git nodejs npm libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# --- The Claude Code CLI the Agent SDK drives ---
RUN npm install -g @anthropic-ai/claude-code

# --- uv (fast Python dep manager), matching how we run locally ---
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /work

# --- Python deps first (cached unless the lock/manifest changes) ---
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# --- Project source (the layer that changes most as the loop edits the agent) ---
COPY . .
RUN uv sync --frozen

# The agent's Bash runs here; creds arrive at `docker run` time as env vars
# (ANTHROPIC_API_KEY, KAGGLE_*), never baked into the image.
CMD ["uv", "run", "eval/run.py"]
