"""Exercise the fused kernel with Triton's CPU interpreter."""
import os

os.environ["TRITON_INTERPRET"] = "1"

import torch

from benchmark import KERNEL_CONFIGS, launch


def main():
    torch.manual_seed(7)
    for m, n, k in [(73, 91, 41), (2048, 2048, 2048)]:
        a, b, c = [torch.randn(shape, dtype=torch.float16)
                   for shape in [(m, k), (k, n), (m, n)]]
        expected = (a.float() @ b.float() + c.float()).relu().half()
        out = torch.empty_like(c)
        configs = KERNEL_CONFIGS if m == 73 else KERNEL_CONFIGS[:1]
        for config in configs:
            launch(a, b, c, out, config)
            torch.testing.assert_close(out, expected, atol=0.1, rtol=0.002)
        print(f"Passed {m} x {n} with K={k}, {len(configs)} configuration(s).", flush=True)


if __name__ == "__main__":
    main()
