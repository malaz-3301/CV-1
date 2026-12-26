import unittest
from b2_engine.search import search_free_paths


class B2BacktrackingTests(unittest.TestCase):

    def test_turning_word(self):
        grid = ["CAX", "XME", "XXR"]
        paths = search_free_paths(grid, ["CAMER"])["CAMER"]
        self.assertIn(
            ((0, 0), (0, 1), (1, 1), (1, 2), (2, 2)),
            paths
        )

    def test_all_paths(self):
        grid = ["CAT", "ARO", "RDX"]
        paths = search_free_paths(grid, ["CAR"])["CAR"]
        self.assertEqual(len(paths), 3)

    def test_no_repeated_cells(self):
        grid = ["AA", "AA"]
        paths = search_free_paths(grid, ["AAAA"])["AAAA"]
        self.assertTrue(paths)
        for path in paths:
            self.assertEqual(len(path), len(set(path)))

    def test_word_longer_than_grid(self):
        grid = ["AB", "CD"]
        paths = search_free_paths(grid, ["ABCDE"])["ABCDE"]
        self.assertEqual(paths, [])


if __name__ == "__main__":
    unittest.main()
