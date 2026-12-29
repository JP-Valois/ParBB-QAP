// Batched evaluation of the Quadratic Programming Bound (QPB) on the GPU.
#pragma once

#include "gpu_compat.hpp"
#include "node.hpp"

// Instance data on the device.
struct DeviceInstance
{
    int  n;
    int* F;
    int* D;
    int* queue_fac;
};

// Data shared by the children of a parent, with one entry per parent of the batch.
struct ParentCache
{
    float*  W;          // eigenvectors of V^T A V                        (sizeMaxSq)
    double* sigma;      // eigenvalues of V^T A V, descending             (sizeMax)
    float*  VW;         // V W                                            (sizeMaxSq)
    double* normFa;     // asymmetry of A                                 (1)
    double* singFa;     // singular values of the antisymmetric part of A (sizeMax)
    float*  C;          // cross-cost matrix of the parent                (sizeMaxSq)
};

struct BoundParams
{
    int    fw_iter;
    double fw_tol;
    int    sinkhorn;
    int    block;
};

// Counters of the instrumented build (make stats).
enum StatIndex
{
    ST_EVALS,           // bound evaluations
    ST_FW_ITERS,        // Frank-Wolfe iterations
    ST_EXIT_PRUNE,      // evaluations ended by the incumbent, by the tolerance,
    ST_EXIT_GAP,        // or by the iteration limit
    ST_EXIT_LIMIT,
    NUM_STATS
};

// Kernels, launched asynchronously on a stream. first_child_d gives the position
// in the batch of one child of each parent.
void launch_parent_setup(const int* first_child_d, const NodeIn* inputs_d,
                         const DeviceInstance& inst, const ParentCache& cache,
                         int parent_count, int block, cudaStream_t stream);

void launch_bounds(const NodeIn* inputs_d, NodeOut* outputs_d, longint* bounds_d,
                   float* iterates_d,
                   const DeviceInstance& inst, const ParentCache& cache,
                   int count, longint UB, const BoundParams& params,
                   cudaStream_t stream, unsigned long long* stats_d);

void launch_gather(const float* iterates_d, const int* slots_d, float* buffer_d,
                   int count, cudaStream_t stream);

void launch_scatter(const float* buffer_d, const int* slots_d, float* iterates_d,
                    int count, cudaStream_t stream);
