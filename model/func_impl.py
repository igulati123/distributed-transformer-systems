import numpy as np


def get_info(comm, rank, mp_size, dp_size, fc_layer, in_dim, out_dim):
    if mp_size * dp_size != comm.Get_size():
        raise ValueError("Parallel dimensions must match the world size")
    if fc_layer not in ("fc_q", "fc_k", "fc_v", "fc_o"):
        raise ValueError("Unknown attention projection")
    row_parallel = fc_layer == "fc_o"
    if (in_dim if row_parallel else out_dim) % mp_size:
        raise ValueError("Sharded dimension must divide evenly across ranks")
    replica, shard = divmod(rank, mp_size)
    mp = comm.Split(color=replica, key=rank)
    dp = comm.Split(color=shard, key=rank)
    return shard, replica, mp, dp, in_dim // mp_size if row_parallel else in_dim, out_dim if row_parallel else out_dim // mp_size


def naive_collect_forward_input(x, mp_comm, mp_size):
    pieces = np.empty((mp_size, *x.shape), dtype=x.dtype)
    mp_comm.Allgather(np.ascontiguousarray(x), pieces)
    return np.concatenate(pieces, axis=-1)


def naive_collect_forward_output(out, mp_comm, mp_size):
    result = np.empty(out.shape, dtype=out.dtype)
    mp_comm.Allreduce(np.ascontiguousarray(out), result)
    return result


def naive_collect_backward_output(output_grad, mp_group_idx, mp_size):
    return np.ascontiguousarray(np.split(output_grad, mp_size, axis=-1)[mp_group_idx])


def naive_collect_backward_x(grad_x, mp_comm, mp_size):
    pieces = np.stack(np.split(grad_x, mp_size, axis=-1))
    local = np.empty_like(pieces[0])
    reduce_scatter = getattr(mp_comm, "Reduce_scatter_block", None) or mp_comm.Reduce_scatter
    reduce_scatter(pieces, local)
    return local
