#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_environment.sh"

case "${1:-}" in
    "")
        if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
            python3 -m venv .venv
        fi
        exec .venv/bin/python -m pip install -r requirements.txt 'matplotlib>=3.6' h5py
        ;;
    --reference)
        if .reference_env/bin/python -c 'import hnswlib, numpy; from importlib.metadata import version; assert version("hnswlib") == "0.8.0"' 2>/dev/null; then
            printf '%s\n' 'The hnswlib environment is ready.'
            exit 0
        fi
        if [[ ! -e .reference_env ]] && command -v micromamba >/dev/null; then
            exec micromamba create --yes --prefix "$PWD/.reference_env" \
                --channel conda-forge python=3.12 numpy hnswlib=0.8.0
        fi
        if ! .reference_env/bin/python -m pip --version >/dev/null 2>&1; then
            python3.12 -m venv .reference_env
        fi
        exec .reference_env/bin/python -m pip install -r requirements.txt 'hnswlib==0.8.0'
        ;;
    *)
        printf '%s\n' 'Usage: ./scripts/setup.sh [--reference]' >&2
        exit 2
        ;;
esac
