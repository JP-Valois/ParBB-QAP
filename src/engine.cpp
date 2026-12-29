#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "heuristics.hpp"

// Margin of the reduced-cost test (absolute and relative), which absorbs the
// rounding errors of the bound and of the reduced costs.
constexpr double RED_COST_TOL_ABS = 1.0;
constexpr double RED_COST_TOL_REL = 1e-6;

template <class T>
static T* device_alloc(size_t count)
{
    void* ptr = nullptr;
    GPU_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    return (T*)ptr;
}

template <class T>
static T* host_alloc(size_t count)
{
    void* ptr = nullptr;
    GPU_CHECK(cudaMallocHost(&ptr, count * sizeof(T)));
    return (T*)ptr;
}

template <class T>
static void to_device(T* dst_d, const T* src_h, size_t count, cudaStream_t stream)
{
    GPU_CHECK(cudaMemcpyAsync(dst_d, src_h, count * sizeof(T), cudaMemcpyHostToDevice, stream));
}

template <class T>
static void to_host(T* dst_h, const T* src_d, size_t count, cudaStream_t stream)
{
    GPU_CHECK(cudaMemcpyAsync(dst_h, src_d, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
}

static int* device_copy(const std::vector<int>& v)
{
    int* ptr = device_alloc<int>(v.size());
    GPU_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
    return ptr;
}


Engine::Engine(const Search& search, const Options& opts, bool time_kernels)
    : capacity_(std::max(opts.batch, search.n)),
      slots_(std::max(opts.pool, capacity_ + search.n)),
      min_free_(slots_),
      params_{opts.fw_iter, opts.fw_tol, opts.sinkhorn, opts.block},
      warm_start_(opts.warm_start),
      parent_cache_(opts.parent_cache),
      host_iterates_(opts.host_iterates),
      time_kernels_(time_kernels)
{
    const size_t M = (size_t)capacity_;

    // The transfer buffers of all batches share one allocation on each side.
    auto aligned = [](size_t bytes) { return (bytes + 255) & ~(size_t)255; };
    const size_t in_bytes    = aligned(M * sizeof(NodeIn));
    const size_t out_bytes   = aligned(M * sizeof(NodeOut));
    const size_t bound_bytes = aligned(M * sizeof(longint));
    const size_t first_bytes = aligned(M * sizeof(int));
    const size_t batch_bytes = in_bytes + out_bytes + bound_bytes + first_bytes;
    slab_h_ = host_alloc<char>(NUM_BATCHES * batch_bytes);
    slab_d_ = device_alloc<char>(NUM_BATCHES * batch_bytes);

    for (int b = 0; b < NUM_BATCHES; ++b) {
        Batch& batch = batches_[b];
        char* h = (char*)slab_h_ + b * batch_bytes;
        char* d = (char*)slab_d_ + b * batch_bytes;
        batch.inputs_h      = (NodeIn*)h;   batch.inputs_d      = (NodeIn*)d;
        h += in_bytes;                      d += in_bytes;
        batch.outputs_h     = (NodeOut*)h;  batch.outputs_d     = (NodeOut*)d;
        h += out_bytes;                     d += out_bytes;
        batch.bounds_h      = (longint*)h;  batch.bounds_d      = (longint*)d;
        h += bound_bytes;                   d += bound_bytes;
        batch.first_child_h = (int*)h;      batch.first_child_d = (int*)d;

        batch.cache.W      = device_alloc<float> (M * sizeMaxSq);
        batch.cache.sigma  = device_alloc<double>(M * sizeMax);
        batch.cache.VW     = device_alloc<float> (M * sizeMaxSq);
        batch.cache.normFa = device_alloc<double>(M);
        batch.cache.singFa = device_alloc<double>(M * sizeMax);
        batch.cache.C      = device_alloc<float> (M * sizeMaxSq);
        GPU_CHECK(cudaStreamCreate(&batch.stream));
        if (time_kernels_) {
            GPU_CHECK(cudaEventCreate(&batch.start));
            GPU_CHECK(cudaEventCreate(&batch.stop));
        }
        if (host_iterates_) {
            batch.host_iterates_h = host_alloc<float>  (M * sizeMaxSq);
            batch.host_iterates_d = device_alloc<float>(M * sizeMaxSq);
            batch.host_slots_h    = host_alloc<int>  (M);
            batch.host_slots_d    = device_alloc<int>(M);
        }
    }
    if (host_iterates_) host_storage_.assign(M * sizeMaxSq, 0.0f);

    iterates_d_ = device_alloc<float>((size_t)slots_ * sizeMaxSq);
    free_slots_.reserve(slots_);
    for (int slot = slots_ - 1; slot >= 0; --slot) free_slots_.push_back(slot);

    inst_.n         = search.n;
    inst_.F         = device_copy(search.F);
    inst_.D         = device_copy(search.D);
    inst_.queue_fac = device_copy(search.queue_fac);

#ifdef STATS
    const unsigned long long zeros[NUM_STATS] = {};
    stats_d_ = device_alloc<unsigned long long>(NUM_STATS);
    GPU_CHECK(cudaMemcpy(stats_d_, zeros, sizeof(zeros), cudaMemcpyHostToDevice));
#endif
}


void Engine::release()
{
    if (released_) return;
    released_ = true;
    for (Batch& batch : batches_) {
        GPU_CHECK(cudaStreamDestroy(batch.stream));
        if (time_kernels_) {
            GPU_CHECK(cudaEventDestroy(batch.start));
            GPU_CHECK(cudaEventDestroy(batch.stop));
        }
        for (void* ptr : {(void*)batch.cache.W, (void*)batch.cache.sigma, (void*)batch.cache.VW,
                          (void*)batch.cache.normFa, (void*)batch.cache.singFa, (void*)batch.cache.C,
                          (void*)batch.host_iterates_d, (void*)batch.host_slots_d})
            if (ptr) GPU_CHECK(cudaFree(ptr));
        for (void* ptr : {(void*)batch.host_iterates_h, (void*)batch.host_slots_h})
            if (ptr) GPU_CHECK(cudaFreeHost(ptr));
    }
    for (void* ptr : {(void*)iterates_d_, slab_d_, (void*)inst_.F, (void*)inst_.D,
                      (void*)inst_.queue_fac, (void*)transfer_d_, (void*)transfer_slots_d_,
                      (void*)stats_d_})
        if (ptr) GPU_CHECK(cudaFree(ptr));
    for (void* ptr : {slab_h_, (void*)transfer_h_})
        if (ptr) GPU_CHECK(cudaFreeHost(ptr));
}


void Engine::track_free_slots()
{
    min_free_ = std::min(min_free_, (int)free_slots_.size());
}


bool Engine::idle() const
{
    for (const Batch& batch : batches_)
        if (batch.size > 0) return false;
    return true;
}


// Pops subproblems from the pool and branches them as long as all their children
// fit in the batch and in the iterate pool. Complete assignments are evaluated here,
// and the children discarded by the reduced-cost test are not bounded.
int Engine::build(Batch& batch, Search& search, int& parents)
{
    const int n = search.n;
    int size = 0;
    parents  = 0;

    while (!search.pool.empty() && size + n <= capacity_ && (int)free_slots_.size() >= n) {
        const Node parent = search.pool.back();
        search.pool.pop_back();

        if (parent.lb >= search.UB) {
            if (parent.slot >= 0) free_slots_.push_back(parent.slot);
            continue;
        }

        const int depth    = parent.depth;
        const int fac      = search.queue_fac[depth];
        const int next_fac = depth + 1 < n ? search.queue_fac[depth + 1] : -1;

        // Positions among the unassigned facilities and the available locations.
        int m = 0, fac_pos = -1, next_pos = -1;
        for (int f = 0, k = 0; f < n; ++f)
            if (parent.mapping[f] == -1) {
                if (f == fac)      fac_pos  = k;
                if (f == next_fac) next_pos = k;
                ++k;
            }
        if (next_pos > fac_pos) --next_pos;       // once the facility is assigned
        int loc_pos[sizeMax];
        for (int l = 0; l < n; ++l)
            loc_pos[l] = parent.available[l] ? m++ : -1;

        const bool has_data = parent.slot >= 0 && m > 2;
        bool iterate_used   = false;
        int  cache_idx      = -1;

        // The pool is a stack: the first location of the queue is generated last,
        // and thus explored first.
        for (int k = n - 1; k >= 0; --k) {
            const int loc = search.queue_loc[k];
            if (!parent.available[loc]) continue;

            if (parent.slot >= 0) {
                const double estimate = (double)parent.fixedCost + parent.boundLast
                                      + (double)parent.redCosts[loc_pos[loc]];
                const double margin   = std::max(RED_COST_TOL_ABS,
                                                 RED_COST_TOL_REL * std::abs(estimate));
                if ((longint)std::ceil(estimate - margin) >= search.UB) continue;
            }

            if (depth + 1 == n) {
                std::vector<int> assignment(parent.mapping, parent.mapping + n);
                assignment[fac] = loc;
                const longint cost = objective(search.F, search.D, n, assignment);
                if (cost < search.UB) {
                    search.UB   = cost;
                    search.best = assignment;
                }
                ++search.bounded;
                continue;
            }

            NodeIn& in = batch.inputs_h[size];
            std::memcpy(in.mapping,   parent.mapping,   sizeof(in.mapping));
            std::memcpy(in.available, parent.available, sizeof(in.available));
            in.mapping[fac]   = (int8_t)loc;
            in.available[loc] = 0;
            in.depth          = (int8_t)(depth + 1);
            in.nextFac        = (int8_t)next_pos;
            in.parentFac      = -1;
            in.parentLoc      = -1;
            in.cacheIdx       = -1;
            in.parentSlot     = -1;
            in.slot           = free_slots_.back();
            free_slots_.pop_back();

            if (has_data) {
                in.parentFac = (int8_t)fac_pos;
                in.parentLoc = (int8_t)loc_pos[loc];
                if (parent_cache_) {
                    if (cache_idx < 0) {
                        cache_idx = parents++;
                        batch.first_child_h[cache_idx] = size;
                    }
                    in.cacheIdx = cache_idx;
                }
                if (warm_start_) {
                    in.parentSlot = parent.slot;
                    iterate_used  = true;
                }
            }
            ++size;
            ++search.bounded;
            measures_.depth_sum += depth + 1;
        }
        search.workload += n - depth;

        // The slot of the parent is released once the batch no longer reads it.
        if (parent.slot >= 0) {
            if (iterate_used) batch.parent_slots.push_back(parent.slot);
            else              free_slots_.push_back(parent.slot);
        }
    }
    return size;
}


int Engine::launch(int b, Search& search)
{
    Batch& batch = batches_[b];
    int parents = 0;
    const int size = build(batch, search, parents);
    track_free_slots();
    if (size == 0) return 0;

    if (host_iterates_) {
        std::memcpy(batch.host_iterates_h, host_storage_.data(),
                    (size_t)size * sizeMaxSq * sizeof(float));
        to_device(batch.host_iterates_d, batch.host_iterates_h, (size_t)size * sizeMaxSq,
                  batch.stream);
    }

    to_device(batch.inputs_d, batch.inputs_h, size, batch.stream);
    if (time_kernels_) GPU_CHECK(cudaEventRecord(batch.start, batch.stream));
    if (parents > 0) {
        to_device(batch.first_child_d, batch.first_child_h, parents, batch.stream);
        launch_parent_setup(batch.first_child_d, batch.inputs_d, inst_, batch.cache,
                            parents, params_.block, batch.stream);
    }
    launch_bounds(batch.inputs_d, batch.outputs_d, batch.bounds_d, iterates_d_,
                  inst_, batch.cache, size, search.UB, params_, batch.stream, stats_d_);
    if (time_kernels_) GPU_CHECK(cudaEventRecord(batch.stop, batch.stream));

    if (host_iterates_) {
        for (int k = 0; k < size; ++k) batch.host_slots_h[k] = batch.inputs_h[k].slot;
        to_device(batch.host_slots_d, batch.host_slots_h, size, batch.stream);
        launch_gather(iterates_d_, batch.host_slots_d, batch.host_iterates_d, size, batch.stream);
        to_host(batch.host_iterates_h, batch.host_iterates_d, (size_t)size * sizeMaxSq,
                batch.stream);
    }
    to_host(batch.outputs_h, batch.outputs_d, size, batch.stream);
    to_host(batch.bounds_h,  batch.bounds_d,  size, batch.stream);

    batch.size = size;
    ++measures_.batches;
    measures_.children += size;
    return size;
}


void Engine::collect(int b, Search& search)
{
    Batch& batch = batches_[b];
    GPU_CHECK(cudaStreamSynchronize(batch.stream));
    if (time_kernels_) {
        float ms = 0.0f;
        GPU_CHECK(cudaEventElapsedTime(&ms, batch.start, batch.stop));
        measures_.kernel_ms += ms;
    }

    for (int k = 0; k < batch.size; ++k) {
        const NodeIn&  in  = batch.inputs_h[k];
        const NodeOut& out = batch.outputs_h[k];
        if (batch.bounds_h[k] >= search.UB) {
            free_slots_.push_back(in.slot);
            continue;
        }
        search.pool.emplace_back();
        Node& node = search.pool.back();
        std::memcpy(node.mapping,   in.mapping,   sizeof(node.mapping));
        std::memcpy(node.available, in.available, sizeof(node.available));
        node.depth     = in.depth;
        node.slot      = in.slot;
        node.boundLast = out.boundLast;
        node.fixedCost = out.fixedCost;
        node.lb        = batch.bounds_h[k];
        std::copy(out.redCosts, out.redCosts + (search.n - in.depth), node.redCosts);
    }

    if (host_iterates_)
        std::memcpy(host_storage_.data(), batch.host_iterates_h,
                    (size_t)batch.size * sizeMaxSq * sizeof(float));

    free_slots_.insert(free_slots_.end(), batch.parent_slots.begin(), batch.parent_slots.end());
    batch.parent_slots.clear();
    batch.size = 0;
}


longint Engine::root_bound()
{
    Batch& batch = batches_[0];
    const Node root = Node::root(inst_.n);
    NodeIn& in = batch.inputs_h[0];
    std::memcpy(in.mapping,   root.mapping,   sizeof(in.mapping));
    std::memcpy(in.available, root.available, sizeof(in.available));
    in.depth     = 0;
    in.parentFac = in.parentLoc = in.nextFac = -1;
    in.cacheIdx  = in.parentSlot = in.slot = -1;

    to_device(batch.inputs_d, batch.inputs_h, 1, batch.stream);
    launch_bounds(batch.inputs_d, batch.outputs_d, batch.bounds_d, iterates_d_,
                  inst_, batch.cache, 1, INF, params_, batch.stream, stats_d_);
    to_host(batch.bounds_h, batch.bounds_d, 1, batch.stream);
    GPU_CHECK(cudaStreamSynchronize(batch.stream));
    return batch.bounds_h[0];
}


void Engine::reserve_transfer(size_t count)
{
    if (count <= transfer_capacity_) return;
    if (transfer_capacity_ > 0) {
        GPU_CHECK(cudaFreeHost(transfer_h_));
        GPU_CHECK(cudaFree(transfer_d_));
        GPU_CHECK(cudaFree(transfer_slots_d_));
    }
    transfer_capacity_ = std::max(count, 2 * transfer_capacity_);
    transfer_h_        = host_alloc<float>  (transfer_capacity_ * sizeMaxSq);
    transfer_d_        = device_alloc<float>(transfer_capacity_ * sizeMaxSq);
    transfer_slots_d_  = device_alloc<int>  (transfer_capacity_);
}


std::vector<float> Engine::export_iterates(const std::vector<Node>& nodes)
{
    std::vector<int> slots;
    for (const Node& node : nodes)
        if (node.slot >= 0) slots.push_back(node.slot);
    if (slots.empty()) return {};

    const size_t entries = slots.size() * sizeMaxSq;
    const cudaStream_t stream = batches_[0].stream;
    reserve_transfer(slots.size());
    to_device(transfer_slots_d_, slots.data(), slots.size(), stream);
    launch_gather(iterates_d_, transfer_slots_d_, transfer_d_, (int)slots.size(), stream);
    to_host(transfer_h_, transfer_d_, entries, stream);
    GPU_CHECK(cudaStreamSynchronize(stream));

    free_slots_.insert(free_slots_.end(), slots.begin(), slots.end());
    return std::vector<float>(transfer_h_, transfer_h_ + entries);
}


bool Engine::import_iterates(std::vector<Node>& nodes, const std::vector<float>& iterates)
{
    std::vector<int> slots;
    for (Node& node : nodes) {
        if (node.slot < 0) continue;
        if (free_slots_.empty()) return false;
        node.slot = free_slots_.back();
        free_slots_.pop_back();
        slots.push_back(node.slot);
    }
    track_free_slots();
    if (slots.empty()) return true;

    const cudaStream_t stream = batches_[0].stream;
    reserve_transfer(slots.size());
    std::copy(iterates.begin(), iterates.end(), transfer_h_);
    to_device(transfer_slots_d_, slots.data(), slots.size(), stream);
    to_device(transfer_d_, transfer_h_, iterates.size(), stream);
    launch_scatter(transfer_d_, transfer_slots_d_, iterates_d_, (int)slots.size(), stream);
    GPU_CHECK(cudaStreamSynchronize(stream));
    return true;
}


std::vector<unsigned long long> Engine::statistics() const
{
    std::vector<unsigned long long> stats(NUM_STATS, 0);
    if (stats_d_)
        GPU_CHECK(cudaMemcpy(stats.data(), stats_d_, NUM_STATS * sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost));
    return stats;
}


void print_memory(long long peak_slots, long long slots, int n, size_t used, size_t total)
{
    std::printf("iterate pool (peak):  %lld of %lld slots\n", peak_slots, slots);
    std::printf("GPU memory:           %zu of %zu MB\n", used >> 20, total >> 20);
    if (slots - peak_slots < n)
        std::printf("Warning: the iterate pool was full, which changes the search; "
                    "use a larger --pool.\n");
}


void print_statistics(const std::vector<unsigned long long>& stats)
{
#ifdef STATS
    const double evals = std::max(1.0, (double)stats[ST_EVALS]);
    std::printf("bound evaluations:    %llu\n", stats[ST_EVALS]);
    std::printf("FW iterations/eval.:  %.2f\n", stats[ST_FW_ITERS] / evals);
    std::printf("ended by incumbent:   %.1f %%\n", 100.0 * stats[ST_EXIT_PRUNE] / evals);
    std::printf("ended by tolerance:   %.1f %%\n", 100.0 * stats[ST_EXIT_GAP] / evals);
    std::printf("ended by limit:       %.1f %%\n", 100.0 * stats[ST_EXIT_LIMIT] / evals);
#else
    (void)stats;
#endif
}
