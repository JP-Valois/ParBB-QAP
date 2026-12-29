// Bounding engine of a process: builds batches of subproblems from its pool,
// bounds them on its GPU, and returns the surviving ones to the pool.
#pragma once

#include <deque>
#include <vector>

#include "bound_qpb.hpp"
#include "node.hpp"
#include "utils.hpp"

// Search state of a process.
struct Search
{
    int n = 0;
    std::vector<int> F, D;                    // flow and distance matrices
    std::vector<int> queue_fac, queue_loc;    // branching orders
    std::deque<Node> pool;                    // subproblems, explored depth-first
    longint          UB = INF;                // incumbent cost
    std::vector<int> best;                    // incumbent (empty: none)
    unsigned long long bounded = 0;           // bounded subproblems, and leaves
    double workload = 0.0;                    // workload of the current round
};

class Engine
{
public:
    static constexpr int NUM_BATCHES = 2;     // double buffering

    // Measures of the batches processed so far.
    struct Measures
    {
        long long batches   = 0;
        long long children  = 0;
        long long depth_sum = 0;              // sum of the depths of the children
        double    kernel_ms = 0.0;            // device time (if the kernels are timed)
    };

    Engine(const Search& search, const Options& opts, bool time_kernels = false);
    ~Engine() { release(); }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Builds batch b from the pool and launches it. Returns its number of children,
    // which is zero if the iterate pool is too full to branch a subproblem.
    int launch(int b, Search& search);

    // Waits for batch b, and inserts its surviving children into the pool.
    void collect(int b, Search& search);

    bool pending(int b) const { return batches_[b].size > 0; }
    bool idle() const;

    // Bound of the root of the search tree.
    longint root_bound();

    // Moves the iterates of subproblems from the device to the host, and back.
    std::vector<float> export_iterates(const std::vector<Node>& nodes);
    bool import_iterates(std::vector<Node>& nodes, const std::vector<float>& iterates);

    const Measures& measures() const { return measures_; }
    int  slots()      const { return slots_; }
    int  peak_slots() const { return slots_ - min_free_; }
    std::vector<unsigned long long> statistics() const;

    void release();

private:
    struct Batch
    {
        int size = 0;                         // number of children (0: not launched)
        NodeIn*  inputs_h  = nullptr;         // host and device buffers
        NodeIn*  inputs_d  = nullptr;
        NodeOut* outputs_h = nullptr;
        NodeOut* outputs_d = nullptr;
        longint* bounds_h  = nullptr;
        longint* bounds_d  = nullptr;
        int*     first_child_h = nullptr;
        int*     first_child_d = nullptr;
        ParentCache      cache{};
        std::vector<int> parent_slots;        // slots released once the batch completes
        cudaStream_t stream{};
        cudaEvent_t  start{}, stop{};
        float* host_iterates_h = nullptr;     // transfers of the --host-iterates ablation
        float* host_iterates_d = nullptr;
        int*   host_slots_h    = nullptr;
        int*   host_slots_d    = nullptr;
    };

    int  build(Batch& batch, Search& search, int& parents);
    void track_free_slots();
    void reserve_transfer(size_t count);

    int         capacity_;
    int         slots_;
    int         min_free_;
    BoundParams params_;
    bool        warm_start_, parent_cache_, host_iterates_, time_kernels_;
    bool        released_ = false;

    DeviceInstance   inst_{};
    float*           iterates_d_ = nullptr;   // iterate pool, one matrix per slot
    std::vector<int> free_slots_;
    Batch            batches_[NUM_BATCHES];
    void*            slab_h_ = nullptr;       // memory of the host and device buffers
    void*            slab_d_ = nullptr;
    std::vector<float> host_storage_;

    float* transfer_h_ = nullptr;             // buffers of the iterates in transit
    float* transfer_d_ = nullptr;
    int*   transfer_slots_d_ = nullptr;
    size_t transfer_capacity_ = 0;

    unsigned long long* stats_d_ = nullptr;
    Measures measures_;
};

// Prints the memory use of the search and, in the instrumented build, the counters.
void print_memory(long long peak_slots, long long slots, int n, size_t used, size_t total);
void print_statistics(const std::vector<unsigned long long>& stats);
