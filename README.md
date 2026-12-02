# HNSW Design Ablations on SIFT

This COP5725 database systems project reimplements Hierarchical Navigable Small World (HNSW) search in Python. It separates two design choices in [the original HNSW paper](https://arxiv.org/abs/1603.09320) by comparing four variants built with the same code.

| Graph structure | Nearest-neighbor selection | Diversified neighbor selection |
| --- | --- | --- |
| Single layer | Flat + nearest | Flat + diversified |
| Multiple layers | HNSW + nearest | HNSW + diversified |

All variants search with squared L2 distance. An exhaustive scan computes the exact top 10 for each query. The evaluation measures Recall@10, query latency, distance computations, and index construction cost.

## Setup and smoke test

Run the commands in the repository root on Linux or Ubuntu under WSL. Use Python 3.10 or newer with venv support. The original Python experiments ran on Ubuntu under WSL2 with Python 3.14.4 and NumPy 2.5.5, using one CPU thread on a Ryzen 9 7945HX. Timings depend on the machine and Python environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m unittest discover -s tests -v
python -m hnsw_study.benchmark --output results/smoke.csv
```

The smoke test runs the four variants and exact search on 500 synthetic vectors.

## Prepare the SIFT data

Use the **SIFT1M** archive from the [TexMex nearest-neighbor benchmark](http://corpus-texmex.irisa.fr/). The main experiment uses the first 50,000 database vectors and the first 200 queries in archive order. Both are 128-dimensional. The size ablation takes the first 10,000 or 25,000 vectors from the same subset and retains the same 200 queries. Each size uses its own exact ground truth.

```bash
mkdir -p data
curl -fL ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz -o data/sift.tar.gz
printf '%s  %s\n' 92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a data/sift.tar.gz | sha256sum -c -
python -m hnsw_study.prepare_sift data/sift.tar.gz data/sift_50k.npz \
  --prefix sift --size 50000 --queries 200
```

If the TexMex FTP server is unreachable, you can use the [ANN-Benchmarks HDF5 copy](https://ann-benchmarks.com/sift-128-euclidean.hdf5) of SIFT1M. These commands check that the selected vectors and queries match the experiment inputs before writing the NPZ file.

```bash
mkdir -p data
curl -fL https://ann-benchmarks.com/sift-128-euclidean.hdf5 -o data/sift-128-euclidean.hdf5
python -m pip install h5py
python - <<'PY'
import hashlib
import h5py
import numpy as np

with h5py.File("data/sift-128-euclidean.hdf5", "r") as sift:
    vectors = sift["train"][:50000].astype("<f4")
    queries = sift["test"][:200].astype("<f4")

digest = hashlib.sha256(vectors.tobytes() + queries.tobytes()).hexdigest()
if digest != "16af0040b6e938bc65d678d0a1c53ac9cd663e4d16f5c2b0017860d4905b41f0":
    raise ValueError("SIFT subset does not match the experiment data")
np.savez("data/sift_50k.npz", vectors=vectors, queries=queries)
PY
```

## Run the main experiment and ablations

The main experiment uses `M=16`, `efConstruction=100`, and three build seeds (42, 43, and 44). Each index is evaluated at `efSearch` values 10, 20, 50, 100, and 200. Queries are timed after warm-up and repeated three times.

```bash
python -u -m hnsw_study.benchmark --dataset data/sift_50k.npz \
  --size 50000 --queries 200 --k 10 --m 16 --ef-construction 100 \
  --ef-search 10 20 50 100 200 --seed 42 --repeats 3 \
  --output results/sift_50k.csv

python -u -m hnsw_study.experiment_queue --skip-reference
```

The queue runs the remaining two main seeds and the following ablations with full HNSW and seed 43. Each family varies one build or dataset setting while sweeping the five `efSearch` values. The default point comes from the corresponding main experiment.

| Ablation | Tested values |
| --- | --- |
| `M` | 8, 16, 32 |
| `efConstruction` | 50, 100, 200 |
| Database size | 10,000, 25,000, 50,000 |

The full run takes substantially longer than the smoke test because it builds a separate index for each graph setting. The queue records progress in `results/formal_50k/status.json` and reuses complete CSV files when restarted. CSV latency is per query, and `mean_query_distance_count` records the mean number of distance computations per query.

An additional single-threaded [hnswlib 0.8.0](https://github.com/nmslib/hnswlib/tree/v0.8.0) reference run used the same 50k vectors. To reproduce it, create a separate Python 3.12 environment at `.reference_env` with the following commands. Building hnswlib from source requires a C++ compiler and Python development headers.

```bash
python3.12 -m venv .reference_env
.reference_env/bin/python -m pip install numpy 'hnswlib==0.8.0'
python -u -m hnsw_study.experiment_queue
```

## Regenerate the figures from the measured CSVs

The [reference results](reference_results) contain the recorded 50k main runs, the ablations, and the hnswlib reference. To regenerate the main aggregate CSV and the main, build-cost, and ablation figures from these results, run the following commands. Matplotlib is needed for this step.

```bash
python -m pip install 'matplotlib>=3.6'
python -m hnsw_study.summarize_results \
  --input-dir reference_results --output-dir reproduction_figures
```

Use `--input-dir results` to plot a fresh run. The output contains `main_50k_summary.csv` and the figures in PNG and SVG formats.
