"""In-memory HNSW based on Malkov and Yashunin's algorithms 1–5."""

import heapq
import math
import random
from sys import getsizeof
from dataclasses import dataclass

import numpy as np

from .exact import squared_l2


@dataclass(frozen=True)
class SearchResult:
    neighbors: list[tuple[float, int]]
    distance_count: int | None


class HNSW:
    """Incremental graph over float32 vectors with sequential integer IDs."""

    def __init__(
        self,
        dimension: int,
        *,
        m: int = 16,
        ef_construction: int = 100,
        hierarchy: bool = True,
        neighbor_selection: str = "diversified",
        seed: int = 0,
    ) -> None:
        if dimension < 1 or m < 2 or ef_construction < m:
            raise ValueError("require dimension >= 1 and ef_construction >= m >= 2")
        if neighbor_selection not in ("nearest", "diversified"):
            raise ValueError("neighbor_selection must be nearest or diversified")
        self.dimension = dimension
        self.m = m
        self.ef_construction = ef_construction
        self.hierarchy = hierarchy
        self.neighbor_selection = neighbor_selection
        self._rng = random.Random(seed)
        self._level_scale = 1.0 / math.log(m)
        self._vectors: list[np.ndarray] = []
        # Each node stores its outgoing neighbors, from layer zero upwards.
        self._links: list[list[list[int]]] = []
        self._entry: int | None = None
        self._max_level = -1
        self._distance_count = 0
        self._build_distance_count = 0

    @property
    def build_distance_count(self) -> int:
        return self._build_distance_count

    def graph_stats(self) -> dict[str, int]:
        """Count arcs and list storage without charging shared Python integers."""
        arcs = 0
        list_bytes = getsizeof(self._links)
        for levels in self._links:
            list_bytes += getsizeof(levels)
            for neighbors in levels:
                arcs += len(neighbors)
                list_bytes += getsizeof(neighbors)
        return {
            "adjacency_entries": arcs,
            "graph_container_bytes": list_bytes,
            "vector_payload_bytes": sum(vector.nbytes for vector in self._vectors),
        }

    def _as_vector(self, values: np.ndarray) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float32)
        if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
            raise ValueError(f"expected a finite vector of shape ({self.dimension},)")
        return vector

    def _distance(self, query: np.ndarray, node: int) -> float:
        self._distance_count += 1
        return float(squared_l2(query, self._vectors[node]))

    def _search_layer(
        self, query: np.ndarray, entries: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        visited = set(entries)
        candidates = [(self._distance(query, node), node) for node in entries]
        heapq.heapify(candidates)
        # Negate both keys so the worst (distance, ID) is at the top.
        best = [(-distance, -node) for distance, node in candidates]
        heapq.heapify(best)

        while candidates:
            distance, node = heapq.heappop(candidates)
            if len(best) == ef and (distance, node) > (-best[0][0], -best[0][1]):
                break
            for neighbor in self._links[node][layer]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                key = (self._distance(query, neighbor), neighbor)
                if len(best) < ef or key < (-best[0][0], -best[0][1]):
                    heapq.heappush(candidates, key)
                    heapq.heappush(best, (-key[0], -key[1]))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-distance, -node) for distance, node in best)

    def _select(self, ranked: list[tuple[float, int]], limit: int) -> list[int]:
        if self.neighbor_selection == "nearest" or len(ranked) <= limit:
            return [node for _, node in ranked[:limit]]

        selected: list[int] = []
        rejected: list[int] = []
        for distance, node in ranked:
            if any(self._distance(self._vectors[node], other) < distance for other in selected):
                rejected.append(node)
            else:
                selected.append(node)
                if len(selected) == limit:
                    return selected

        # Keep pruned candidates to fill unused slots, as in Algorithm 4.
        selected.extend(rejected[:limit - len(selected)])
        return selected

    def add(self, values: np.ndarray) -> int:
        """Insert one vector, copying it so callers can reuse their inputs."""
        vector = self._as_vector(values).copy()
        before = self._distance_count
        node = len(self._vectors)
        level = int(-math.log(1.0 - self._rng.random()) * self._level_scale)
        if not self.hierarchy:
            level = 0
        self._vectors.append(vector)
        self._links.append([[] for _ in range(level + 1)])

        if self._entry is not None:
            entries = [self._entry]
            for layer in range(self._max_level, level, -1):
                entries = [self._search_layer(vector, entries, 1, layer)[0][1]]
            for layer in range(min(level, self._max_level), -1, -1):
                ranked = self._search_layer(vector, entries, self.ef_construction, layer)
                selected = self._select(ranked, self.m)
                self._links[node][layer] = selected
                degree_limit = 2 * self.m if layer == 0 else self.m
                for neighbor in selected:
                    neighbors = self._links[neighbor][layer]
                    neighbors.append(node)
                    if len(neighbors) > degree_limit:
                        distances = sorted(
                            (self._distance(self._vectors[neighbor], other), other)
                            for other in neighbors
                        )
                        self._links[neighbor][layer] = self._select(distances, degree_limit)
                entries = [candidate for _, candidate in ranked]

        if level > self._max_level:
            self._entry = node
            self._max_level = level
        self._build_distance_count += self._distance_count - before
        return node

    def query(self, values: np.ndarray, k: int, *, ef_search: int) -> SearchResult:
        """Return up to k neighbors, sorted by squared distance then ID."""
        if k < 1 or ef_search < k:
            raise ValueError("require ef_search >= k >= 1")
        vector = self._as_vector(values)
        if self._entry is None:
            return SearchResult([], 0)

        before = self._distance_count
        entries = [self._entry]
        for layer in range(self._max_level, 0, -1):
            entries = [self._search_layer(vector, entries, 1, layer)[0][1]]
        ranked = self._search_layer(vector, entries, ef_search, 0)
        return SearchResult(ranked[:k], self._distance_count - before)
