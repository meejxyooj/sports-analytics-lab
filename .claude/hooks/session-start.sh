#!/bin/bash
set -euo pipefail

# Only run in remote Claude Code on the web environments
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

echo "Installing Agentic AI Lab dependencies..."

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"

cd "$PROJECT_DIR"

# Install project with dev dependencies (tests + linter)
pip install -e ".[dev]" -q

echo "Dependencies installed successfully."
