"""Compare collectives and sharded gradients against reference implementations."""
import numpy as np
import torch
from mpi4py import MPI

from mpi_wrapper.comm import Communicator
from train import Decoder


def main():
    native = MPI.COMM_WORLD
    comm = Communicator(native)
    rank, size = comm.Get_rank(), comm.Get_size()
    x = np.arange(size * 3, dtype=np.float32) + rank * 10
    cases = [(comm.Alltoall, native.Alltoall, x.size, ()),
             (comm.Allgather, native.Allgather, x.size * size, ())]
    for op in [MPI.SUM, MPI.MIN, MPI.MAX]:
        cases.extend([(comm.Allreduce, native.Allreduce, x.size, (op,)),
                      (comm.Reduce_scatter, native.Reduce_scatter_block, x.size // size, (op,))])
    for custom, builtin, count, args in cases:
        result = np.empty(count, x.dtype)
        expected = np.empty_like(result)
        custom(x, result, *args)
        builtin(x, expected, *args)
        np.testing.assert_array_equal(result, expected)

    torch.set_num_threads(1)
    torch.manual_seed(17)
    dense = Decoder(Communicator(MPI.COMM_SELF))
    torch.manual_seed(17)
    sharded = Decoder(comm)
    tokens = torch.arange(24).reshape(2, 12) % 16
    expected, actual = dense(tokens), sharded(tokens)
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for name, param in sharded.named_parameters():
        grad = dense.get_parameter(name).grad
        if name in ("q", "k", "v", "o"):
            grad = grad.chunk(size, dim=0 if name == "o" else 1)[rank]
        torch.testing.assert_close(param.grad, grad, atol=2e-6, rtol=2e-5)
    comm.Barrier()
    if rank == 0:
        print(f"Verified collectives, logits and every parameter gradient on {size} rank(s).")


if __name__ == "__main__":
    main()
