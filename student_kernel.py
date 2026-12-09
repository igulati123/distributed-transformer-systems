import triton
import triton.language as tl


KERNEL_CONFIGS = [
    dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=32, num_warps=8, num_stages=4),
    dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=4, num_stages=4),
    dict(BLOCK_M=64, BLOCK_N=256, BLOCK_K=32, num_warps=8, num_stages=4),
    dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=3),
]


@triton.jit
def matmul_add_relu_kernel_fp16(
    a_ptr, b_ptr, c_ptr, d_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn,
    stride_cm, stride_cn, stride_dm, stride_dn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        k = block * BLOCK_K + lanes
        a = tl.load(a_ptr + rows[:, None] * stride_am + k[None, :] * stride_ak,
                    (rows[:, None] < M) & (k[None, :] < K), other=0.)
        b = tl.load(b_ptr + k[:, None] * stride_bk + cols[None, :] * stride_bn,
                    (k[:, None] < K) & (cols[None, :] < N), other=0.)
        acc = tl.dot(a, b, acc)
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    bias = tl.load(c_ptr + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
                   valid, other=0.).to(tl.float32)
    tl.store(d_ptr + rows[:, None] * stride_dm + cols[None, :] * stride_dn,
             tl.maximum(acc + bias, 0.), valid)
