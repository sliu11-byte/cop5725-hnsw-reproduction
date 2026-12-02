# HNSW Design Ablations on SIFT

This COP5725 database systems project reimplements Hierarchical Navigable Small World (HNSW) search in Python. It separates two design choices in [the original HNSW paper](https://arxiv.org/abs/1603.09320) by comparing four variants built with the same code.

| Graph structure | Nearest-neighbor selection | Diversified neighbor selection |
| --- | --- | --- |
| Single layer | Flat + nearest | Flat + diversified |
| Multiple layers | HNSW + nearest | HNSW + diversified |

All variants search with squared L2 distance. An exhaustive scan computes the exact top 10 for each query. The evaluation measures Recall@10, query latency, distance computations, and index construction cost.

## Quick start

Run these commands from the repository root on Linux or Ubuntu under WSL. Use Python 3.10 or newer with venv support. On Ubuntu, install the `python3-venv` package if it is missing. The scripts use the repository's virtual environment and set the CPU thread count to one.

```bash
./scripts/setup.sh
./scripts/run_smoke.sh
./scripts/prepare_sift.sh
```

The smoke test runs the unit tests and benchmarks the four variants and exact search on 500 synthetic vectors. Data preparation uses the [ANN-Benchmarks HTTPS copy of SIFT1M](https://ann-benchmarks.com/sift-128-euclidean.hdf5) and checks that the selected vectors match the experimental input. If you already have the [original TexMex archive](http://corpus-texmex.irisa.fr/), place it at `data/sift.tar.gz` before running the script. The script reuses a prepared `data/sift_50k.npz` on later runs.

## Run the experiments

After preparing the data, run the script for the experiment you want to reproduce.

| Experiment | Command | Settings |
| --- | --- | --- |
| 50k main comparison | `./scripts/run_main_50k.sh` | Four graph variants, seeds 42, 43, 44 |
| Connection budget | `./scripts/run_connection_ablation.sh` | `M` = 8, 16, 32 |
| Construction budget | `./scripts/run_construction_ablation.sh` | `efConstruction` = 50, 100, 200 |
| Dataset size | `./scripts/run_size_ablation.sh` | 10,000, 25,000, 50,000 vectors |
| Optional hnswlib reference | `./scripts/run_hnswlib_reference.sh` | hnswlib 0.8.0, 50k vectors, seed 43 |

The main experiment uses the first 50,000 database vectors and the first 200 queries in SIFT1M archive order. The vectors have 128 dimensions. Each index uses `M=16` and `efConstruction=100`, and is evaluated at `efSearch` values 10, 20, 50, 100, and 200. Queries are timed after warm-up and repeated three times. The original runs used one CPU thread on a Ryzen 9 7945HX with Ubuntu WSL2, Python 3.14.4, and NumPy 2.5.5. Timings depend on the machine and Python environment.

Each ablation uses full HNSW with seed 43 and varies one setting while sweeping the five `efSearch` values. The size ablation uses nested prefixes of the 50k database and the same queries, with exact ground truth computed for each size. If the shared 50k baseline is missing, the ablation script runs it first. Each script reuses complete output CSVs on restart. The main seed 42 CSV is written to `results/sift_50k.csv`; the other CSVs, logs, and progress files are in `results/formal_50k/`.

For the optional [hnswlib reference](https://github.com/nmslib/hnswlib/tree/v0.8.0), set up the separate Python 3.12 environment once. The setup script uses conda-forge if `micromamba` is available. The pip installation route requires Python 3.12 with venv support, a C++ compiler, and Python development headers.

```bash
./scripts/setup.sh --reference
./scripts/run_hnswlib_reference.sh
```

## Regenerate the figures

The [reference results](reference_results) contain the recorded main runs, the ablations, and the hnswlib reference. Run the figure script to write the aggregate CSV and the main, build-cost, and ablation figures in PNG and SVG formats to `reproduction_figures/`.

```bash
./scripts/plot_results.sh
```

To plot a fresh run, use `./scripts/plot_results.sh --input-dir results`.
