# Distributed Transformer Systems

A small causal Transformer distributes its attention heads across MPI processes. A separate Triton experiment fuses matrix multiplication, addition and ReLU into one GPU kernel. Both experiments include a numerical reference check.

## Train with MPI

Install Python 3.12 and an MPI runtime such as Microsoft MPI on Windows or Open MPI on Linux. From the repository root in an activated virtual environment, run:

```shell
python -m pip install -r requirements.txt
mpiexec -n 2 python verify.py
mpiexec -n 4 python train.py --mp-size 2 --steps 40
```

The training command creates two data-parallel replicas with two tensor-parallel ranks each. Each rank holds columns of the query, key and value projections and the matching rows of the output projection. Ranks sum their attention outputs before the residual connection. During backpropagation they sum gradients at the shared attention input. Corresponding shards in different replicas average their gradients before the AdamW update.

The model learns to predict the next token in a repeating sequence of 16 integers. In a four-process Windows CPU run, mean training cross-entropy fell from **2.91550** at step 1 to **0.00432** at step 40. The synthetic task makes the distributed training run easy to reproduce.

## Check the communication

`mpi_wrapper/comm.py` implements all-reduce, all-to-all, all-gather and reduce-scatter with point-to-point MPI messages. All-reduce uses a root reduction and broadcast. The other operations exchange equal-sized buffers between pairs of ranks.

`verify.py` checks all four collectives against native MPI, then compares logits and every parameter gradient with an identically initialized dense model. These checks passed on two ranks. Ten starter tests also passed, covering data partitioning, process groups, and forward and backward tensor collection.

## Run the fused GEMM

`student_kernel.py` computes **D = ReLU(A × B + C)** with FP16 inputs, an FP32 accumulator and one FP16 output store. Each program owns a rectangular output tile. Masked loads handle the final partial tile along each dimension.

With a CUDA-capable NVIDIA GPU and CUDA-enabled PyTorch, run:

```shell
python -m pip install -r requirements-gpu.txt
python benchmark.py --size 2048
```

The benchmark checks the output against PyTorch, measures median kernel latency and prints the fastest runnable tile, warp and pipeline configuration for the device. GPU latency and throughput have not been measured for this edition. To check the same kernel with Triton's CPU interpreter, install the GPU requirements and run `python verify_kernel.py`.

## Project origins

Rebuilt from the PA2 starter interfaces for UC San Diego's Spring 2026 CSE 291 / DSC 291 Machine Learning Systems course. This portfolio edition includes a standalone CPU training example, a dense-model gradient comparison and a GPU benchmark.
