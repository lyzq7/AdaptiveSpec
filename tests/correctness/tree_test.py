import random
import unittest

import torch
from tree_reference import Reference, Topology, audit, rope

torch.set_num_threads(1)


class Tree(unittest.TestCase):
    def test_visibility(self):
        a = audit()
        self.assertEqual(a["positions"], [0, 1, 2, 3, 3, 4, 4, 4])
        self.assertEqual(a["mask"][5], [1, 1, 1, 1, 0, 1, 0, 0])
        self.assertLess(a["max_path_error"], 1e-11)
        self.assertEqual(a["sibling_error"], 0)
        self.assertGreater(a["branch_change"], 1e-6)

    def test_random_trees(self):
        rng = random.Random(123)
        model = Reference()
        for n in range(1, 24):
            tree = Topology([-1] + [rng.randrange(j) for j in range(1, n)])
            ids = [rng.randrange(64) for _ in range(n)]
            out = model.forward(ids, tree.visible, tree.position)
            for i in range(n):
                expected = model.linear([ids[j] for j in tree.path(i)])[-1]
                torch.testing.assert_close(out[i], expected, rtol=1e-11, atol=1e-11)

    def test_commit(self):
        tree = Topology([-1, 0, 0, 1, 2, 3])
        self.assertEqual(
            tree.commit([1, 2, 3, 4, 5, 6], [2, 4, 5, 6, 8, 7], 0), ([1, 3, 5], 7)
        )
        self.assertEqual(
            tree.commit([1, 2, 3, 4, 5, 6], [3, 4, 7, 6, 8, 7], 0), ([2], 7)
        )
        self.assertEqual(
            tree.commit([1, 2, 3, 4, 5, 6], [9, 4, 5, 6, 8, 7], 0), ([], 9)
        )
        with self.assertRaises(ValueError):
            tree.commit([1, 2, 2, 4, 5, 6], [2, 4, 5, 6, 8, 7], 0)

    def test_invalid_or_cross_branch(self):
        for parents in ([], [0], [-1, -1], [-1, 2]):
            with self.assertRaises(ValueError):
                Topology(parents)
        model = Reference()
        a = Topology([-1, 0, 0])
        x = [10, 20, 30]
        correct = model.forward(x, a.visible, a.position)
        wrong = model.forward(
            x, torch.ones((3, 3), dtype=torch.bool).tril(), a.position
        )
        self.assertGreater((correct[2] - wrong[2]).abs().max().item(), 1e-4)

    def test_rope_preserves_norm(self):
        x = torch.arange(24, dtype=torch.float64).view(2, 3, 4)
        torch.testing.assert_close(
            x.norm(dim=-1), rope(x, torch.arange(3)).norm(dim=-1)
        )


if __name__ == "__main__":
    unittest.main()
