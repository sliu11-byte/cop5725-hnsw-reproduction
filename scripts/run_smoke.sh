#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_environment.sh"

require_environment
.venv/bin/python -m unittest discover -s tests -v
exec .venv/bin/python -u -m hnsw_study.benchmark --output results/smoke.csv "$@"
