import numpy as np
from mpi4py import MPI


class Communicator:
    """Equal-count collectives over contiguous NumPy buffers."""

    def __init__(self, comm):
        self.comm = comm
        self.total_bytes_transferred = 0

    def Get_size(self):
        return self.comm.Get_size()

    def Get_rank(self):
        return self.comm.Get_rank()

    def Barrier(self):
        self.comm.Barrier()

    def Split(self, key, color):
        return Communicator(self.comm.Split(color=color, key=key))

    def Allreduce(self, src_array, dest_array, op=MPI.SUM):
        rank, size = self.Get_rank(), self.Get_size()
        dest_array[...] = src_array
        if rank == 0:
            temp = np.empty_like(dest_array)
            for peer in range(1, size):
                self.comm.Recv(temp, peer, 10)
                op.Reduce_local(temp, dest_array)
            for peer in range(1, size):
                self.comm.Send(dest_array, peer, 11)
        else:
            self.comm.Send(src_array, 0, 10)
            self.comm.Recv(dest_array, 0, 11)
        self.total_bytes_transferred += 2 * src_array.nbytes * (size - 1 if rank == 0 else 1)

    myAllreduce = Allreduce

    def _exchange(self, send, receive):
        rank, size = self.Get_rank(), self.Get_size()
        for step in range(size):
            target = (rank + step) % size
            source = (rank - step) % size
            outgoing, incoming = send(target), receive(source)
            if step == 0:
                np.copyto(incoming, outgoing)
            else:
                self.comm.Sendrecv(outgoing, target, 12, incoming, source, 12)
                self.total_bytes_transferred += outgoing.nbytes + incoming.nbytes

    def Allgather(self, src_array, dest_array):
        blocks = dest_array.reshape(self.Get_size(), *src_array.shape)
        self._exchange(lambda peer: src_array, blocks.__getitem__)

    def Alltoall(self, src_array, dest_array):
        size = self.Get_size()
        send = src_array.reshape(size, -1)
        recv = dest_array.reshape(size, -1)
        self._exchange(send.__getitem__, recv.__getitem__)

    myAlltoall = Alltoall

    def Reduce_scatter(self, src_array, dest_array, op=MPI.SUM):
        contributions = np.empty_like(src_array).reshape(self.Get_size(), *dest_array.shape)
        self.Alltoall(src_array, contributions)
        dest_array[...] = contributions[0]
        for contribution in contributions[1:]:
            op.Reduce_local(contribution, dest_array)
