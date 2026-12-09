"""A head-sharded causal decoder trained on cyclic token sequences."""
import argparse
import math

import numpy as np
import torch
from mpi4py import MPI
from torch import nn
from torch.nn import functional as F

from data.data_parallel_preprocess import split_data
from model.func_impl import get_info, naive_collect_forward_output
from mpi_wrapper.comm import Communicator


def sum_tensor(x, group):
    array = x.detach().contiguous().numpy()
    return torch.from_numpy(naive_collect_forward_output(array, group, group.Get_size()))


class CopyToShards(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        return sum_tensor(grad, ctx.group), None


class SumFromShards(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        return sum_tensor(x, group)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class Decoder(nn.Module):
    def __init__(self, mp, width=32, heads=4, vocab=16, length=12):
        super().__init__()
        ranks, rank = mp.Get_size(), mp.Get_rank()
        if heads % ranks or width % heads:
            raise ValueError("Each shard must own an equal number of whole heads")
        self.mp = mp
        self.heads = heads // ranks
        self.head_dim = width // heads
        self.tokens = nn.Embedding(vocab, width)
        self.position = nn.Parameter(torch.randn(length, width) * 0.02)
        self.norm = nn.LayerNorm(width)

        def shard(axis):
            weight = torch.randn(width, width) / math.sqrt(width)
            return nn.Parameter(weight.chunk(ranks, dim=axis)[rank].contiguous().clone())

        self.q, self.k, self.v = (shard(1) for _ in range(3))
        self.o = shard(0)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                nn.ReLU(), nn.Linear(width * 2, width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))

    def forward(self, tokens):
        x = self.tokens(tokens) + self.position[:tokens.size(1)]
        shared = CopyToShards.apply(self.norm(x), self.mp)

        def project(weight):
            return (shared @ weight).reshape(*tokens.shape, self.heads, self.head_dim).transpose(1, 2)

        heads = F.scaled_dot_product_attention(project(self.q), project(self.k), project(self.v),
                                               is_causal=True)
        local = heads.transpose(1, 2).reshape(*tokens.shape, -1)
        x = x + SumFromShards.apply(local @ self.o, self.mp)
        return self.readout(x + self.ff(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mp-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    world = Communicator(MPI.COMM_WORLD)
    size, rank = world.Get_size(), world.Get_rank()
    if args.mp_size not in (1, 2, 4) or size % args.mp_size:
        parser.error("mp-size must be 1, 2 or 4 and divide MPI world size")
    replicas = size // args.mp_size
    _, _, mp, dp, _, _ = get_info(world, rank, args.mp_size, replicas, "fc_q", 32, 32)
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = Decoder(mp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    rng = np.random.default_rng(31)
    for step in range(1, args.steps + 1):
        starts = rng.integers(0, 16, (8 * replicas, 1))
        seq = (starts + np.arange(13)) % 16
        x, y = split_data(seq[:, :-1], seq[:, 1:], args.mp_size, replicas, rank)
        optimizer.zero_grad()
        logits = model(torch.tensor(x, dtype=torch.long))
        loss = F.cross_entropy(logits.flatten(0, 1), torch.tensor(y.flatten(), dtype=torch.long))
        loss.backward()
        if replicas > 1:
            for param in model.parameters():
                param.grad.copy_(sum_tensor(param.grad, dp) / replicas)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            average = sum_tensor(loss.detach().reshape(1), dp).item() / replicas
            if rank == 0:
                print(f"step {step:3d}  mean cross-entropy {average:.5f}", flush=True)


if __name__ == "__main__":
    main()
