#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_environment.sh"

require_environment
if [[ -f data/sift_50k.npz ]]; then
    printf '%s\n' 'Reusing data/sift_50k.npz'
    exit 0
fi

mkdir -p data
subset=$(mktemp data/sift_50k.XXXXXX)
download=
trap 'rm -f -- "$subset" "${download:-}"' EXIT
if [[ -f data/sift.tar.gz ]]; then
    printf '%s  %s\n' \
        92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a \
        data/sift.tar.gz | sha256sum -c -
    .venv/bin/python -m hnsw_study.prepare_sift data/sift.tar.gz "$subset" \
        --prefix sift --size 50000 --queries 200
else
    archive=data/sift-128-euclidean.hdf5
    if [[ ! -f "$archive" ]]; then
        download=$(mktemp data/sift-128-euclidean.XXXXXX)
        curl --fail --location --retry 2 https://ann-benchmarks.com/sift-128-euclidean.hdf5 \
            --output "$download"
        mv -- "$download" "$archive"
    fi
    .venv/bin/python - "$archive" "$subset" <<'PYTHON'
import hashlib
import sys

import h5py
import numpy as np

with h5py.File(sys.argv[1], "r") as sift:
    vectors = sift["train"][:50000].astype("<f4")
    queries = sift["test"][:200].astype("<f4")

digest = hashlib.sha256(vectors.tobytes() + queries.tobytes()).hexdigest()
if digest != "16af0040b6e938bc65d678d0a1c53ac9cd663e4d16f5c2b0017860d4905b41f0":
    raise ValueError("SIFT subset does not match the experiment data")
with open(sys.argv[2], "wb") as output:
    np.savez(output, vectors=vectors, queries=queries)
PYTHON
fi
mv -- "$subset" data/sift_50k.npz
printf '%s\n' 'Prepared data/sift_50k.npz'
