# ParBB-QAP

ParBB-QAP solves the Quadratic Assignment Problem (QAP) to proven optimality by parallel
branch-and-bound. Given a flow matrix *F* between *n* facilities and a distance matrix *D* between
*n* locations, it finds the assignment of the facilities to the locations that minimizes the total
flow × distance, and proves that no other assignment costs less.

This version runs on GPUs. It bounds the subproblems with the Quadratic Programming Bound (QPB) of
Anstreicher and Brixius [1], and evaluates tens of thousands of bounds concurrently on each GPU,
one thread per subproblem. A single-GPU driver and a multi-GPU driver (one MPI process per GPU)
share the same bounding engine, on NVIDIA (CUDA) and AMD (HIP) GPUs.

## The paper

Jean-Philippe Valois, Guillaume Helbecque, and Nouredine Melab, *GPU-accelerated Parallel
Branch-and-Bound for the Quadratic Assignment Problem with Batched Quadratic Programming Bounds*,
submitted to Computers & Operations Research.

```bibtex
@article{valois2027parbbqap,
  author  = {Valois, Jean-Philippe and Helbecque, Guillaume and Melab, Nouredine},
  title   = {{GPU}-accelerated Parallel Branch-and-Bound for the Quadratic Assignment Problem
             with Batched Quadratic Programming Bounds},
  journal = {Computers \& Operations Research},
  year    = {2027},
  note    = {submitted}
}
```

## Layout

| path | content |
|---|---|
| `src/main.cpp`, `src/main_mpi.cpp` | the single-GPU and multi-GPU drivers |
| `src/engine.cpp` | the bounding engine: construction of the batches, iterate pool, transfers |
| `src/bound_qpb.cu` | the kernels: QPB, and the data shared by the children of a parent |
| `src/heuristics.cpp` | the prioritization rules, and the greedy + 2-opt heuristic |
| `src/utils.cpp` | the options, the instance reader, the reports |
| `include/` | the headers; `gpu_compat.hpp` maps the CUDA runtime to HIP |
| `instances/` | the 21 instances of the paper, from QAPLIB [2] |

## Building

Requirements: GNU Make, a C++17 compiler, CUDA or ROCm, and, for the multi-GPU driver, MPI and
Boost.MPI built with that MPI.

```bash
make                      # NVIDIA: parbb_qap and parbb_qap_mpi
make single               # the single-GPU driver only (no MPI needed)
make GPU=hip              # AMD
make stats                # instrumented executables, *_stats
```

The variables at the top of the `Makefile` select the compilers, the paths (`CUDA_HOME`,
`ROCM_PATH`, `BOOST_HOME`), the GPU architectures (`GPU_ARCH`), and the largest instance size
(`SIZEMAX`, 32 by default). Run `make clean` before changing any of them. On a Cray system, use
`make GPU=hip CXX=CC MPICXX=CC`.

The NVIDIA build is tested on A100 GPUs with CUDA 13.0, GCC 14.2, Open MPI 4.1.6, and Boost 1.83.
The experiments of the paper on AMD MI250X GPUs (ROCm 6.3.4, Cray MPICH) used an earlier revision
of the code; the AMD build of this version has not been tested.

## Running

```bash
./parbb_qap --inst instances/nug20.dat --ub 2571
mpirun -np 4 ./parbb_qap_mpi --inst instances/nug24.dat
```

The first command starts from the optimal cost plus one. It returns the optimal cost, 2570, after
9,507,848 bounded nodes, in about 10 seconds on one A100. The second starts from the greedy + 2-opt
solution, on four GPUs. Run at most one process per GPU: process *r* uses GPU *r* modulo the number
of GPUs it sees.

An instance file holds *n*, *F*, and *D*, with nonnegative integer entries, in the format of QAPLIB,
with any line breaks. The first matrix is taken as *F* and the second as *D*. Some files, such as
nug20, give the distances first: facilities and locations then exchange roles, which does not change
the optimal cost.

The main options are listed below; an invalid option prints all of them.

| option | meaning | default |
|---|---|---|
| `--inst <file>` | instance file | required |
| `--ub greedy\|inf\|<value>` | initial incumbent cost | `greedy` |
| `--order-fac`, `--order-loc` `prio\|std` | prioritized or standard order of the facilities and locations | `prio` |
| `--fw-iter`, `--fw-tol` | iteration limit and tolerance of the Frank–Wolfe iterations | 15, 1e-5 |
| `--batch` | batch capacity *M* | 50000 |
| `--rho` | synchronization workload factor *ρ* (multi-GPU) | 50 |
| `--pool` | slots of the iterate pool, 4 KB each with `SIZEMAX=32` | 500000 |
| `--block` | thread-block size | 32 (NVIDIA), 256 (AMD) |
| `--out` | file that receives the solution (*n* and the cost, then the location of each facility, numbered from 1) | none |

A value given to `--ub` is a strict limit: the solver only looks for assignments that cost less,
hence the optimal cost plus one in the first command. If there is none, it says so and writes no
solution file.

The iterate pool holds the warm starts of the pending subproblems in GPU memory. The solver reports
its peak use; if the pool is full, the run must be repeated with a larger `--pool`. With the default
options, the solver takes about 14 GB of GPU memory on an A100, including 2 GB for the pool.

On AMD GPUs, `export HSA_SCRATCH_LIMIT_GB=8` allows the kernels to use enough private memory.

## Reproducing the paper

The default parameters are those of the paper. On the same type of GPU and with the same software
versions, the number of bounded nodes is deterministic: it depends only on the options and on the
number of processes. *opt* is the optimal cost given in Table 2.

The size of the iterate pool (`--pool`) does not affect the results, as long as the pool is not
full. On NVIDIA A100 GPUs, the runs of the paper used 5,000,000 slots. On AMD MI250X GPUs, they used
500,000 slots, the default value, except the run of kra30a, which used 1,000,000. Each of the two
dies of an MI250X module counts as one GPU, as in the paper.

| result | options |
|---|---|
| Table 2 (root gaps) | `--root-bound` |
| Table 3 | `--ub <opt+1>`, alone, then with `--no-warm-start`, `--host-iterates`, `--no-parent-cache`, or `--no-double-buffer`; `parbb_qap_stats` counts the Frank–Wolfe iterations (not for timings) |
| Figure 7, Section 4.2 | `--ub <opt+1>` with `--fw-iter`, `--batch`, `--fw-tol`, or `--block` |
| Figure 8 | `--time-limit 1800` with the configurations below |
| Table 4 | no option, and `--ub <opt+1>`, with `parbb_qap` on one GPU and `parbb_qap_mpi` on several |
| Figures 9 and 10, Table 5 | `--ub <opt+1>`, with `parbb_qap` on one GPU and `parbb_qap_mpi` on several |
| Table 6 | `parbb_qap_mpi` with `--ub <opt+1>`, `--profile`, `--batch`, and `--rho`; `--round-log <prefix>` records the size and device time of the batches of every round |
| Table 7 | `--ub <opt+1>` with `parbb_qap_mpi` on 2048 MI250X GPUs |

| configuration of Figure 8 | options |
|---|---|
| none | `--ub inf --order-fac std --order-loc std` |
| greedy + 2-opt | `--order-fac std --order-loc std` |
| prio. F | `--ub inf --order-loc std` |
| prio. D | `--ub inf --order-fac std` |
| prio. F+D | `--ub inf` |
| all | none |

`--host-iterates` adds the transfers that storing the iterates on the host would require; the kernels
still read them from the GPU memory.

The root gaps of Table 2 were computed on a CPU, with an implementation of the same bound in double
precision. After 15 iterations, the two implementations may differ slightly (by at most 0.3 points
on these instances), since the linear assignment problems can have several optimal solutions.

## References

[1] K. M. Anstreicher, N. W. Brixius, A new bound for the quadratic assignment problem based on
convex quadratic programming, *Mathematical Programming* 89 (3) (2001) 341–357.
[doi:10.1007/PL00011402](https://doi.org/10.1007/PL00011402)

[2] R. E. Burkard, S. E. Karisch, F. Rendl, QAPLIB – A quadratic assignment problem library,
*Journal of Global Optimization* 10 (4) (1997) 391–403.
[doi:10.1023/A:1008293323270](https://doi.org/10.1023/A:1008293323270). The instances are distributed
under CC BY 4.0 ([doi:10.7488/ds/3428](https://doi.org/10.7488/ds/3428)).
