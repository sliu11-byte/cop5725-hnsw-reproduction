import unittest

import numpy as np

from hnsw_study.exact import exact_top_k, recall_at_k
from hnsw_study.index import HNSW


class SearchTests(unittest.TestCase):
    def test_exact_ties_and_missing_neighbors(self):
        vectors = np.array([[1, 0], [-1, 0], [0, 1], [0, 0]], dtype=np.float32)
        truth = exact_top_k(vectors, np.zeros(2), 2)
        self.assertEqual(truth, [(0.0, 3), (1.0, 0)])
        self.assertEqual(recall_at_k([(0.0, 3)], truth), 0.5)

    def test_empty_singleton_and_duplicate_vectors(self):
        index = HNSW(2)
        query = np.zeros(2)
        self.assertEqual(index.query(query, 3, ef_search=3).neighbors, [])
        index.add(query)
        self.assertEqual(index.query(query, 3, ef_search=3).neighbors, [(0.0, 0)])
        index.add(query)
        self.assertEqual(
            index.query(query, 3, ef_search=3).neighbors, [(0.0, 0), (0.0, 1)]
        )

    def test_ablation_variants_build_valid_graphs_and_find_neighbors(self):
        rng = np.random.default_rng(11)
        vectors = rng.normal(size=(128, 5)).astype(np.float32)
        queries = rng.normal(size=(8, 5)).astype(np.float32)
        truth = [exact_top_k(vectors, query, 5) for query in queries]
        for hierarchy in (False, True):
            for selection in ("nearest", "diversified"):
                with self.subTest(hierarchy=hierarchy, selection=selection):
                    index = HNSW(
                        5, m=6, ef_construction=32, hierarchy=hierarchy,
                        neighbor_selection=selection, seed=7,
                    )
                    for expected_id, vector in enumerate(vectors):
                        self.assertEqual(index.add(vector), expected_id)
                    self.assertEqual(max(map(len, index._links)) > 1, hierarchy)
                    for node, levels in enumerate(index._links):
                        for layer, neighbors in enumerate(levels):
                            self.assertNotIn(node, neighbors)
                            self.assertEqual(len(neighbors), len(set(neighbors)))
                            self.assertLessEqual(len(neighbors), 12 if layer == 0 else 6)
                            for other in neighbors:
                                self.assertTrue(0 <= other < len(vectors))
                                self.assertLess(layer, len(index._links[other]))

                    build_count = index.build_distance_count
                    self.assertGreater(build_count, 0)
                    answers = [index.query(query, 5, ef_search=64) for query in queries]
                    self.assertEqual(index.build_distance_count, build_count)
                    mean_recall = np.mean([
                        recall_at_k(answer.neighbors, expected)
                        for answer, expected in zip(answers, truth, strict=True)
                    ])
                    self.assertGreaterEqual(mean_recall, 0.95)
                    self.assertTrue(all(answer.distance_count > 0 for answer in answers))

    def test_neighbor_heuristic_prefers_a_different_direction(self):
        vectors = [[1, 0], [2, 0], [0, 3]]
        ranked = [(1.0, 0), (4.0, 1), (9.0, 2)]
        for selection, expected in (("nearest", [0, 1]), ("diversified", [0, 2])):
            index = HNSW(2, neighbor_selection=selection)
            for vector in vectors:
                index.add(vector)
            self.assertEqual(index._select(ranked, 2), expected)


if __name__ == "__main__":
    unittest.main()
