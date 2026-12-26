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

    def test_block_parameters_and_rms(self):
        model = Reference()
        params = [model.emb, model.out, *(w for layer in model.layers for w in layer)]
        self.assertEqual(sum(w.numel() for w in params), 6656)
        x = torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=torch.float64)
        expected = torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=torch.float64)
        expected[0] /= (12.5 + 1e-6) ** 0.5
        torch.testing.assert_close(model.norm(x), expected)

    def test_residual_and_gated_ffn(self):
        model = Reference()
        ids = [3, 2, 3, 1]
        # 输出投影和门控输入归零以后，两个残差支路必须严格保留原输入。
        normal = model.linear(ids)
        for weights in model.layers:
            weights[3].zero_()
            weights[4].zero_()
        expected = model.norm(model.emb[ids]) @ model.out
        self.assertEqual(tuple(expected.shape), (4, 64))
        torch.testing.assert_close(model.linear(ids), expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(normal, expected))

    def test_explicit_heads_against_grouped(self):
        model = Reference()
        ids = [8, 6, 7, 5, 3, 0, 9]
        # 单查询头、单位置的对照只切真实前缀，不构造完整方阵或广播 KV。
        x = model.emb[ids]
        for wq, wk, wv, wo, wg, wu, wd in model.layers:
            z = model.norm(x)
            positions = torch.arange(len(ids))
            q = rope((z @ wq).reshape(-1, 4, 4).transpose(0, 1), positions)
            k = rope((z @ wk).reshape(-1, 2, 4).transpose(0, 1), positions)
            v = (z @ wv).reshape(-1, 2, 4)
            rows = []
            for t in range(len(ids)):
                heads = []
                for h in range(4):
                    group = h // 2
                    logits = k[group, : t + 1] @ q[h, t] * 0.5
                    heads.append(logits.softmax(0) @ v[: t + 1, group])
                rows.append(torch.cat(heads))
            x = x + torch.stack(rows) @ wo
            z = model.norm(x)
            x = x + ((z @ wg) * torch.sigmoid(z @ wg) * (z @ wu)) @ wd
        output = model.linear(ids)
        torch.testing.assert_close(
            model.norm(x) @ model.out, output, rtol=1e-12, atol=1e-12
        )
        changed = model.linear([*ids[:-1], 14])
        torch.testing.assert_close(output[:-1], changed[:-1], rtol=0, atol=0)
        self.assertFalse(torch.equal(output[-1], changed[-1]))

    def test_rope_preserves_norm(self):
        x = torch.arange(24, dtype=torch.float64).view(2, 3, 4)
        torch.testing.assert_close(
            x.norm(dim=-1), rope(x, torch.arange(3)).norm(dim=-1)
        )


if __name__ == "__main__":
    unittest.main()
