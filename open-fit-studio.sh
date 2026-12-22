#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="$SCRIPT_DIR/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "FIT is not installed yet. Run ./install.sh first." >&2
  exit 1
fi
if [ ! -f "$SCRIPT_DIR/ui/dist/index.html" ]; then
  echo "Studio UI is not built yet. Run ./install.sh or: cd ui && npm ci && npm run build" >&2
  exit 1
fi

if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
  project_path="$1"
  shift
  exec "$PYTHON" -m fit.cli studio --project "$project_path" "$@"
elif [ -n "${FIT_PROJECTS_ROOT:-}" ]; then
  exec "$PYTHON" -m fit.cli studio --projects-root "$FIT_PROJECTS_ROOT" "$@"
else
  exec "$PYTHON" -m fit.cli studio "$@"
fi
