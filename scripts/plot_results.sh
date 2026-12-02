#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_environment.sh"

require_environment
exec .venv/bin/python -m hnsw_study.summarize_results \
    --input-dir reference_results --output-dir reproduction_figures "$@"
