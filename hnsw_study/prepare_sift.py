"""Convert a TexMex SIFT archive into a benchmark NPZ file."""

import argparse
from pathlib import Path
import tarfile

import numpy as np


def read_fvecs(
    archive: tarfile.TarFile, name: str, limit: int | None
) -> np.ndarray:
    member = archive.getmember(name)
    source = archive.extractfile(member)
    if source is None:
        raise ValueError(f"{name} is not a regular file")
    with source:
        prefix = source.read(4)
        if len(prefix) != 4:
            raise ValueError(f"{name} is empty or truncated")
        dimension = int.from_bytes(prefix, "little", signed=True)
        if dimension < 1 or member.size % (4 * (dimension + 1)):
            raise ValueError(f"invalid fvecs dimensions or file size in {name}")
        row_bytes = 4 * (dimension + 1)
        rows = member.size // row_bytes
        if limit is not None:
            rows = min(rows, limit)
        raw = prefix + source.read(rows * row_bytes - 4)
    if len(raw) != rows * row_bytes:
        raise ValueError(f"truncated vector data in {name}")
    words = np.frombuffer(raw, dtype="<i4").reshape(rows, dimension + 1)
    if not np.all(words[:, 0] == dimension):
        raise ValueError(f"inconsistent row dimensions in {name}")
    return np.ascontiguousarray(words[:, 1:].view("<f4"), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", default="siftsmall", help="TexMex directory and file prefix")
    parser.add_argument("--size", type=int, help="maximum number of database vectors")
    parser.add_argument("--queries", type=int, help="maximum number of queries")
    args = parser.parse_args()
    if any(limit is not None and limit < 1 for limit in (args.size, args.queries)):
        parser.error("limits must be positive")

    with tarfile.open(args.archive, "r:gz") as archive:
        prefix = f"{args.prefix}/{args.prefix}"
        vectors = read_fvecs(archive, f"{prefix}_base.fvecs", args.size)
        queries = read_fvecs(archive, f"{prefix}_query.fvecs", args.queries)
    if vectors.shape[1] != queries.shape[1]:
        raise ValueError("database and query dimensions do not match")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez(output, vectors=vectors, queries=queries)
    print(f"Wrote {len(vectors)} vectors and {len(queries)} queries to {args.output}")


if __name__ == "__main__":
    main()
