"""Run paired HNSW ablations on synthetic or user-supplied vectors."""

import argparse
import csv
from functools import partial
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

import numpy as np

from .exact import exact_top_k, recall_at_k
from .index import HNSW, SearchResult


METHODS = {
    "flat_nearest": (False, "nearest"),
    "flat_diversified": (False, "diversified"),
    "hnsw_nearest": (True, "nearest"),
    "hnsw_diversified": (True, "diversified"),
}


def load_data(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    if args.dataset:
        with np.load(args.dataset, allow_pickle=False) as data:
            return tuple(
                np.asarray(data[name][:limit], dtype=np.float32)
                for name, limit in (("vectors", args.size), ("queries", args.queries))
            )

    rng = np.random.default_rng(args.seed)
    centers = rng.normal(0, 3, size=(8, args.dim))

    def sample(size: int) -> np.ndarray:
        if args.distribution == "uniform":
            values = rng.uniform(-1, 1, size=(size, args.dim))
        else:
            values = centers[rng.integers(len(centers), size=size)]
            values += rng.normal(0, 1, size=values.shape)
        return values.astype(np.float32)

    return sample(args.size or 500), sample(args.queries or 50)


def measure(search, queries: np.ndarray, repeats: int):
    for query in queries[:10]:
        search(query)
    elapsed_ms = []
    results = []
    for repeat in range(repeats):
        for query in queries:
            start = perf_counter_ns()
            answer = search(query)
            elapsed_ms.append((perf_counter_ns() - start) / 1e6)
            if repeat == 0:
                results.append(answer)
    mean_ms = float(np.mean(elapsed_ms))
    mean_count = ""
    if results[0].distance_count is not None:
        mean_count = float(np.mean([r.distance_count for r in results]))
    return results, {
        "mean_query_ms": mean_ms,
        "p95_query_ms": float(np.percentile(elapsed_ms, 95)),
        "estimated_qps": 1000 / mean_ms,
        "mean_query_distance_count": mean_count,
    }


def run(args: argparse.Namespace):
    vectors, queries = load_data(args)
    if (
        vectors.ndim != 2 or queries.ndim != 2
        or vectors.shape[1] == 0 or vectors.shape[1] != queries.shape[1]
        or len(vectors) < args.k or len(queries) == 0
        or not np.isfinite(vectors).all() or not np.isfinite(queries).all()
    ):
        raise ValueError("expected matching finite 2-D arrays, at least k vectors and one query")

    metadata = {
        "dataset": str(args.dataset.resolve()) if args.dataset else args.distribution,
        "vectors": len(vectors),
        "dimensions": vectors.shape[1],
        "queries": len(queries),
        "k": args.k,
        "seed": args.seed,
        "repeats": args.repeats,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }

    def exact(query: np.ndarray) -> SearchResult:
        return SearchResult(exact_top_k(vectors, query, args.k), len(vectors))

    exact_results, timings = measure(exact, queries, args.repeats)
    yield {
        **metadata,
        "method": "exact",
        "m": "",
        "ef_construction": "",
        "ef_search": "",
        "recall_at_k": 1.0,
        **timings,
        "build_seconds": "",
        "build_distance_count": "",
    }

    method = getattr(args, "method", None)
    for name in (method,) if method else METHODS:
        if name == "hnswlib":
            search, build_seconds, stats = build_reference(args, vectors)
        else:
            hierarchy, selection = METHODS[name]
            index = HNSW(
                vectors.shape[1],
                m=args.m,
                ef_construction=args.ef_construction,
                hierarchy=hierarchy,
                neighbor_selection=selection,
                seed=args.seed,
            )
            start = perf_counter_ns()
            for vector in vectors:
                index.add(vector)
            build_seconds = (perf_counter_ns() - start) / 1e9
            search = index.query
            stats = {
                **index.graph_stats(),
                "build_distance_count": index.build_distance_count,
                "reference_serialized_bytes": "",
            }

        for ef_search in args.ef_search:
            search_at_ef = partial(search, k=args.k, ef_search=ef_search)
            results, timings = measure(search_at_ef, queries, args.repeats)
            recall = np.mean([
                recall_at_k(found.neighbors, truth.neighbors)
                for found, truth in zip(results, exact_results, strict=True)
            ])
            yield {
                **metadata,
                "method": name,
                "m": args.m,
                "ef_construction": args.ef_construction,
                "ef_search": ef_search,
                "recall_at_k": float(recall),
                **timings,
                "build_seconds": build_seconds,
                **stats,
            }


def build_reference(args: argparse.Namespace, vectors: np.ndarray):
    import hnswlib

    start = perf_counter_ns()
    index = hnswlib.Index(space="l2", dim=vectors.shape[1])
    index.init_index(
        max_elements=len(vectors), M=args.m,
        ef_construction=args.ef_construction, random_seed=args.seed,
    )
    index.add_items(vectors, num_threads=1)
    build_seconds = (perf_counter_ns() - start) / 1e9

    def search(query: np.ndarray, k: int, *, ef_search: int) -> SearchResult:
        if index.ef != ef_search:
            index.set_ef(ef_search)
        labels, distances = index.knn_query(query, k=k, num_threads=1)
        pairs = sorted(
            (float(distance), int(label))
            for distance, label in zip(distances[0], labels[0], strict=True)
        )
        return SearchResult(pairs, None)

    return search, build_seconds, {
        "build_distance_count": "",
        "reference_serialized_bytes": index.index_file_size(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="NPZ with vectors and queries arrays")
    parser.add_argument("--distribution", choices=("clustered", "uniform"), default="clustered")
    parser.add_argument("--size", type=int, help="synthetic size or limit on NPZ vectors")
    parser.add_argument("--queries", type=int, help="synthetic count or limit on NPZ queries")
    parser.add_argument("--dim", type=int, default=16, help="synthetic vector dimension")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=8)
    parser.add_argument("--ef-construction", type=int, default=40)
    parser.add_argument("--ef-search", type=int, nargs="+", default=[10, 20, 50, 100])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--method", choices=(*METHODS, "hnswlib"))
    parser.add_argument("--output", type=Path, default=Path("results/pilot.csv"))
    args = parser.parse_args()
    if (
        min(args.k, args.dim, args.repeats) < 1
        or args.seed < 0
        or (args.size is not None and args.size < args.k)
        or (args.queries is not None and args.queries < 1)
        or not args.ef_construction >= args.m >= 2
        or any(ef < args.k for ef in args.ef_search)
    ):
        parser.error("invalid size, dimensions, seed, or search/build parameters")

    rows = list(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for row in rows:
        row["process_peak_rss_kib"] = peak_rss_kib
    columns = dict.fromkeys(key for row in rows for key in row)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
