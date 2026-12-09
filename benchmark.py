import argparse

import torch
import triton

from student_kernel import KERNEL_CONFIGS, matmul_add_relu_kernel_fp16


def launch(a, b, c, out, config):
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, config["BLOCK_M"]), triton.cdiv(n, config["BLOCK_N"]))
    matmul_add_relu_kernel_fp16[grid](a, b, c, out, m, n, k, *a.stride(), *b.stride(),
                                      *c.stride(), *out.stride(), **config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=2048)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("highest")
    print(torch.cuda.get_device_name())
    times = []
    for m, n, k in [(73, 91, 41), (args.size,) * 3]:
        a, b, c = [torch.randn(shape, device="cuda", dtype=torch.float16)
                   for shape in [(m, k), (k, n), (m, n)]]
        out = torch.empty_like(c)
        reference = (a.float() @ b.float() + c.float()).relu().half()
        for config in KERNEL_CONFIGS:
            try:
                launch(a, b, c, out, config)
            except triton.runtime.errors.OutOfResources as error:
                print(f"Skipping {config}: {error}")
                continue
            torch.testing.assert_close(out, reference, atol=0.1, rtol=0.002)
            if m == args.size and n == args.size:
                ms = triton.testing.do_bench(lambda: launch(a, b, c, out, config), return_mode="median")
                times.append((ms, config))
                print(f"{ms:.3f} ms  {config}")
    if not times:
        raise RuntimeError("No runnable configuration")
    ms, config = min(times, key=lambda item: item[0])
    print(f"Fastest: {ms:.3f} ms  {config}")


if __name__ == "__main__":
    main()
