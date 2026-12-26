"""第 26–39、97 讲的可执行参考。纯 FP64 合成权重，不用于声称真实模型加速。"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Topology:
    parents: list[int]

    def __post_init__(self):
        if not self.parents or self.parents[0] != -1:
            raise ValueError("expected one root")
        n = len(self.parents)
        self.visible = torch.eye(n, dtype=torch.bool)
        self.position = torch.zeros(n, dtype=torch.long)
        for i, p in enumerate(self.parents[1:], 1):
            if not 0 <= p < i:
                raise ValueError("topological order required")
            # 当前行只继承父行的可见集合，绝不能直接 tril：兄弟有先后下标却没有因果关系。
            self.visible[i] |= self.visible[p]
            self.position[i] = self.position[p] + 1

    def path(self, i):
        return torch.where(self.visible[i])[0].tolist()

    def commit(self, tokens, greedy, root):
        """从已知 pending 节点出发，父节点的 logits 决定可接受的子节点。"""
        if len(tokens) != len(greedy) or len(tokens) != len(self.parents):
            raise ValueError("bad tree size")
        i, accepted = root, []
        while True:
            matches = [
                j
                for j, p in enumerate(self.parents)
                if p == i and tokens[j] == greedy[i]
            ]
            if len(matches) > 1:
                raise ValueError("identical siblings must be merged")
            if not matches:
                return accepted, greedy[i]
            i = matches[0]
            accepted.append(i)


def rope(x, pos):
    # [H,T,D] -> 成对旋转；频率独立于物理行号，兄弟的角度可相同。
    d = x.shape[-1]
    freq = 10000.0 ** (-torch.arange(0, d, 2, dtype=x.dtype) / d)
    phase = pos[:, None] * freq
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        (a * phase.cos() - b * phase.sin(), b * phase.cos() + a * phase.sin()), dim=-1
    ).flatten(-2)


class Reference:
    """两层 pre-norm + GQA，Q 4 头、KV 2 头、头维 4；所有张量归实例或当前调用拥有。"""

    def __init__(self, seed=2026):
        rng = torch.Generator().manual_seed(seed)

        def matrix(m, n):
            return torch.randn(m, n, dtype=torch.float64, generator=rng) / math.sqrt(m)

        self.emb = matrix(64, 16)
        self.layers = [
            [
                matrix(16, 16),
                matrix(16, 8),
                matrix(16, 8),
                matrix(16, 16),
                matrix(16, 32),
                matrix(16, 32),
                matrix(32, 16),
            ]
            for _ in range(2)
        ]
        self.out = matrix(16, 64)

    @staticmethod
    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    @torch.inference_mode()
    def forward(self, ids, visible, positions):
        n = len(ids)
        x = self.emb[torch.tensor(ids)]
        # 参考版显式存 [4,T,T] 矩阵，时间 O(T²D)，空间 O(T²H)，便于查错。
        for wq, wk, wv, wo, wg, wu, wd in self.layers:
            z = self.norm(x)
            q = rope((z @ wq).view(n, 4, 4).transpose(0, 1), positions)
            k = rope((z @ wk).view(n, 2, 4).transpose(0, 1), positions)
            v = (z @ wv).view(n, 2, 4).transpose(0, 1)
            scores = q @ k.repeat_interleave(2, dim=0).transpose(1, 2) / 2
            weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
            heads = weights @ v.repeat_interleave(2, dim=0)
            x = x + heads.transpose(0, 1).reshape(n, 16) @ wo
            z = self.norm(x)
            x = x + (F.silu(z @ wg) * (z @ wu)) @ wd
        return self.norm(x) @ self.out

    def linear(self, ids):
        n = len(ids)
        return self.forward(
            ids, torch.ones((n, n), dtype=torch.bool).tril(), torch.arange(n)
        )


def audit():
    # [3,7] 是公共前缀，11 是 pending，12/13 分叉，各自继续延展。
    tree = Topology([-1, 0, 1, 2, 2, 3, 4, 4])
    ids = [3, 7, 11, 12, 13, 15, 16, 17]
    model = Reference()
    logits = model.forward(ids, tree.visible, tree.position)
    errors = []
    for i in range(len(ids)):
        linear = model.linear([ids[j] for j in tree.path(i)])
        errors.append((linear[-1] - logits[i]).abs().max().item())
    altered = ids.copy()
    altered[4] = 44
    delta = model.forward(altered, tree.visible, tree.position) - logits
    return {
        "shape": list(logits.shape),
        "max_path_error": max(errors),
        "sibling_error": delta[[0, 1, 2, 3, 5]].abs().max().item(),
        "branch_change": delta[[4, 6, 7]].abs().max().item(),
        "positions": tree.position.tolist(),
        "mask": tree.visible.int().tolist(),
    }


if __name__ == "__main__":
    import json

    torch.set_num_threads(1)
    print(json.dumps(audit()))
