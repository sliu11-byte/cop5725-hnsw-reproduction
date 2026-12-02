"""Run the remaining SIFT experiments serially, with restartable outputs."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import asdict, dataclass

from .benchmark import METHODS


OUTPUT = Path("results/formal_50k")
DATASET = Path("data/sift_50k.npz")
SEARCH_WIDTHS = (10, 20, 50, 100, 200)


@dataclass(frozen=True)
class Job:
    name: str
    method: str | None
    seed: int = 43
    size: int = 50_000
    m: int = 16
    ef_construction: int = 100

    @property
    def output(self) -> Path:
        if self.method is None:
            return OUTPUT.parent / f"{self.name}.csv"
        return OUTPUT / f"{self.name}.csv"

    def command(self, output: Path) -> list[str]:
        python = (
            str(Path(".reference_env/bin/python").absolute())
            if self.method == "hnswlib" else sys.executable
        )
        command = [
            python, "-u", "-m", "hnsw_study.benchmark",
            "--dataset", str(DATASET), "--size", str(self.size), "--queries", "200",
            "--k", "10", "--m", str(self.m), "--ef-construction", str(self.ef_construction),
            "--seed", str(self.seed), "--repeats", "3",
            "--ef-search", *map(str, SEARCH_WIDTHS), "--output", str(output),
        ]
        if self.method is not None:
            command.extend(("--method", self.method))
        return command

    def complete(self, output: Path) -> bool:
        if not output.is_file():
            return False
        with output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        methods = (self.method,) if self.method is not None else METHODS
        runs = list(product(methods, SEARCH_WIDTHS))
        if len(rows) != 1 + len(runs) or rows[0]["method"] != "exact":
            raise ValueError(f"Unexpected result rows in {output}")
        for row, (method, width) in zip(rows[1:], runs, strict=True):
            expected = {
                "method": method, "seed": str(self.seed), "vectors": str(self.size),
                "queries": "200", "k": "10", "m": str(self.m),
                "ef_construction": str(self.ef_construction), "ef_search": str(width),
                "repeats": "3",
            }
            if any(row[key] != value for key, value in expected.items()):
                raise ValueError(f"Unexpected configuration in {output}")
        return True


def experiment_groups() -> dict[str, list[Job]]:
    return {
        "main": [
            Job("sift_50k", None, seed=42),
            *[Job(f"main_seed{seed}_{method}", method, seed=seed)
              for seed in (43, 44) for method in METHODS],
        ],
        "size": [
            Job("budget_n10000", "hnsw_diversified", size=10_000),
            Job("budget_n25000", "hnsw_diversified", size=25_000),
        ],
        "connections": [
            Job("budget_m8", "hnsw_diversified", m=8),
            Job("budget_m32", "hnsw_diversified", m=32),
        ],
        "construction": [
            Job("budget_efc50", "hnsw_diversified", ef_construction=50),
            Job("budget_efc200", "hnsw_diversified", ef_construction=200),
        ],
        "reference": [Job("reference_hnswlib", "hnswlib")],
    }


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-reference", action="store_true", help="skip the optional hnswlib run",
    )
    groups = experiment_groups()
    parser.add_argument("--experiment", choices=groups, help="run a single experiment group")
    args = parser.parse_args()
    if args.experiment == "reference" and args.skip_reference:
        parser.error("--experiment reference cannot be combined with --skip-reference")
    if args.experiment:
        jobs = groups[args.experiment]
        if args.experiment in ("size", "connections", "construction"):
            baseline = next(
                job for job in groups["main"]
                if job.seed == 43 and job.method == "hnsw_diversified"
            )
            jobs = [baseline, *jobs]
    else:
        jobs = [*groups["main"][1:], *groups["size"], *groups["connections"],
                *groups["construction"], *groups["reference"]]
        if args.skip_reference:
            jobs = [job for job in jobs if job.method != "hnswlib"]

    status_name = f"status_{args.experiment}.json" if args.experiment else "status.json"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute_queue(jobs, OUTPUT / status_name)


def execute_queue(jobs: list[Job], status_path: Path) -> None:
    if not DATASET.is_file():
        raise FileNotFoundError(DATASET)
    statuses = {}
    for job in jobs:
        output = job.output
        statuses[job.name] = {
            **asdict(job),
            "status": "complete" if job.complete(output) else "queued",
            "csv": str(output),
            "log": str(OUTPUT / f"{job.name}.log"),
            "command": job.command(output),
        }

    def write_status() -> None:
        pending = status_path.with_suffix(".json.tmp")
        pending.write_text(
            json.dumps({"updated_at": timestamp(), "jobs": list(statuses.values())}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        pending.replace(status_path)

    write_status()
    complete_count = sum(record["status"] == "complete" for record in statuses.values())
    print(f"Reusing {complete_count} of {len(jobs)} runs. Progress: {status_path}", flush=True)
    environment = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    for job in jobs:
        record = statuses[job.name]
        if record["status"] == "complete":
            continue
        record.update(status="running", started_at=timestamp())
        write_status()
        print(f"{record['started_at']}  START {job.name}", flush=True)
        with Path(record["log"]).open("a", encoding="utf-8") as log:
            try:
                result = subprocess.run(
                    record["command"], env=environment, stdout=log, stderr=subprocess.STDOUT,
                    check=False,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"benchmark exited with code {result.returncode}")
                if not job.complete(Path(record["csv"])):
                    raise RuntimeError("benchmark did not write a complete CSV")
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                record.update(status="failed", error=str(error))
            else:
                record["status"] = "complete"
        record["finished_at"] = timestamp()
        write_status()
        print(f"{record['finished_at']}  {record['status'].upper()} {job.name}", flush=True)

    if any(record["status"] == "failed" for record in statuses.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
