// Single-GPU driver.

#include <chrono>
#include <cstdio>

#include "engine.hpp"
#include "heuristics.hpp"

int main(int argc, char** argv)
{
    const Options opts = parse_options(argc, argv, false);

    Search search;
    read_instance(opts.inst, search.n, search.F, search.D);

    int devices = 0;
    GPU_CHECK(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        std::fprintf(stderr, "Error: no GPU found\n");
        return 1;
    }
    GPU_CHECK(cudaSetDevice(0));
    cudaDeviceProp device;
    GPU_CHECK(cudaGetDeviceProperties(&device, 0));

    const auto begin = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    };

    // Branching orders and initial incumbent.
    search.queue_fac = ordering_queue(search.F, search.n, opts.order_fac, true);
    search.queue_loc = ordering_queue(search.D, search.n, opts.order_loc, false);
    if (opts.ub == "greedy")
        search.UB = greedy_2opt(search.F, search.D, search.n, search.queue_fac, search.best);
    else if (opts.ub != "inf")
        search.UB = std::stoll(opts.ub);

    Engine engine(search, opts);
    print_parameters(opts, search.n, search.UB, device.name);

    if (opts.root_bound) {
        std::printf("root bound:           %lld\n", engine.root_bound());
        return 0;
    }

    // Two batches are in flight: the host collects and builds one while the GPU
    // bounds the other.
    search.pool.push_back(Node::root(search.n));
    search.bounded = 1;
    const int batches = opts.double_buffer ? Engine::NUM_BATCHES : 1;
    bool timeout = false;
    for (int b = 0; ; b = (b + 1) % batches) {
        if (engine.pending(b)) engine.collect(b, search);
        if (opts.time_limit > 0.0 && elapsed() >= opts.time_limit) timeout = true;
        if (!search.pool.empty() && !timeout) engine.launch(b, search);
        if (engine.idle()) break;
    }
    if (!search.pool.empty() && !timeout) {
        std::fprintf(stderr, "Error: the iterate pool is full; use a larger --pool\n");
        return 2;
    }

    size_t mem_free = 0, mem_total = 0;
    GPU_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
    const std::vector<unsigned long long> stats = engine.statistics();
    engine.release();
    const double time = elapsed();

    std::printf("status:               %s\n", timeout ? "time limit" : "complete");
    print_result(search.UB, !search.best.empty(), search.bounded, time);
    print_memory(engine.peak_slots(), engine.slots(), search.n, mem_total - mem_free, mem_total);
    print_statistics(stats);
    if (!opts.out.empty() && !search.best.empty())
        save_solution(opts.out, search.UB, search.best);
    return 0;
}
