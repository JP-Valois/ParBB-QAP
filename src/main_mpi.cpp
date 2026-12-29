// Multi-GPU driver: synchronous multi-pool branch-and-bound, with one process per
// GPU. Each round explores the local pools, synchronizes the incumbent, and shares
// the work between the processes.

#include <mpi.h>
#include <boost/mpi.hpp>
#include <boost/serialization/array.hpp>
#include <boost/serialization/utility.hpp>
#include <boost/serialization/vector.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "engine.hpp"
#include "heuristics.hpp"

namespace mpi = boost::mpi;

constexpr int TAG_WORK     = 1;
constexpr int TAG_SOLUTION = 2;

namespace boost { namespace serialization {
template <class Archive>
void serialize(Archive& ar, Node& node, const unsigned int)
{
    ar & make_array(node.mapping,   sizeMax);
    ar & make_array(node.available, sizeMax);
    ar & node.depth;
    ar & node.slot;
    ar & make_array(node.redCosts,  sizeMax);
    ar & node.boundLast;
    ar & node.fixedCost;
    ar & node.lb;
}
}}

struct Transfer { int from, to, count; };

// Pairs the largest pool with an empty one, which receives half of it, as long as
// there is an empty pool and a pool with more than one subproblem.
static std::vector<Transfer> transfer_plan(std::vector<int> sizes)
{
    std::vector<Transfer> plan;
    while (true) {
        const auto smallest = std::min_element(sizes.begin(), sizes.end());
        const auto largest  = std::max_element(sizes.begin(), sizes.end());
        if (*smallest > 0 || *largest <= 1) return plan;
        const int count = *largest / 2;
        plan.push_back({(int)(largest - sizes.begin()), (int)(smallest - sizes.begin()), count});
        *largest  -= count;
        *smallest += count;
    }
}


int main(int argc, char** argv)
{
    mpi::environment  env(argc, argv);
    mpi::communicator world;
    const MPI_Comm comm = world;
    const int  rank   = world.rank();
    const int  size   = world.size();
    const bool master = rank == 0;

    const Options opts = parse_options(argc, argv, true, master);

    int devices = 0;
    GPU_CHECK(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        if (master) std::fprintf(stderr, "Error: no GPU found\n");
        return 1;
    }
    GPU_CHECK(cudaSetDevice(rank % devices));
    cudaDeviceProp device;
    GPU_CHECK(cudaGetDeviceProperties(&device, rank % devices));

    // The master reads the instance and computes the orders and the incumbent.
    Search search;
    std::vector<int> initial;
    if (master) {
        read_instance(opts.inst, search.n, search.F, search.D);
        search.queue_fac = ordering_queue(search.F, search.n, opts.order_fac, true);
        search.queue_loc = ordering_queue(search.D, search.n, opts.order_loc, false);
        if (opts.ub == "greedy")
            search.UB = greedy_2opt(search.F, search.D, search.n, search.queue_fac, initial);
        else if (opts.ub != "inf")
            search.UB = std::stoll(opts.ub);
        print_parameters(opts, search.n, search.UB, device.name, size);
    }
    mpi::broadcast(world, search.n,         0);
    mpi::broadcast(world, search.F,         0);
    mpi::broadcast(world, search.D,         0);
    mpi::broadcast(world, search.queue_fac, 0);
    mpi::broadcast(world, search.queue_loc, 0);
    mpi::broadcast(world, search.UB,        0);
    const int n = search.n;

    // The round log requires the timing of the phases and of the kernels.
    const bool logging = !opts.round_log.empty();
    const bool timing  = opts.profile || logging;
    Engine engine(search, opts, logging);
    std::ostringstream log;
    if (logging)
        log << "round,pool,batches,children,mean_depth,kernel_ms,"
               "compute_s,idle_s,sync_s,share_s,sent,received\n";

    world.barrier();
    const double begin = MPI_Wtime();
    enum { COMPUTE, IDLE, SYNC, SHARE, NUM_PHASES };
    double total[NUM_PHASES] = {}, phase[NUM_PHASES] = {}, last = begin;
    auto stop_phase = [&](int p) {
        if (!timing) return;
        const double now = MPI_Wtime();
        phase[p]  = now - last;
        total[p] += phase[p];
        last = now;
    };

    // Initial distribution: the children of the root are dealt round-robin.
    if (master) {
        search.bounded = 1;
        for (int loc = 0; loc < n; ++loc) {
            Node child = Node::root(n);
            child.mapping[search.queue_fac[0]] = (int8_t)loc;
            child.available[loc] = 0;
            child.depth = 1;
            if (loc % size == 0) search.pool.push_back(child);
            else                 world.send(loc % size, TAG_WORK, child);
        }
    } else {
        for (int loc = rank; loc < n; loc += size) {
            Node child;
            world.recv(0, TAG_WORK, child);
            search.pool.push_back(child);
        }
    }

    const double threshold = opts.rho * (n - 1);
    bool warned = false;
    if (timing) last = MPI_Wtime();

    for (long long round = 0; ; ++round) {
        const size_t           pool_before = search.pool.size();
        const Engine::Measures before      = engine.measures();
        long long sent = 0, received = 0;

        // Phase 1: local branch-and-bound, until the pool is empty, the incumbent
        // improves, or the workload reaches the threshold.
        const longint UB_before = search.UB;
        search.workload = 0.0;
        bool full = false;
        for (int b = 0; ; b = (b + 1) % Engine::NUM_BATCHES) {
            if (engine.pending(b)) engine.collect(b, search);
            if (!search.pool.empty() && search.workload < threshold && search.UB == UB_before
                && engine.launch(b, search) == 0 && !search.pool.empty() && engine.idle()) {
                full = true;
                if (!warned)
                    std::fprintf(stderr, "Warning: the iterate pool of process %d is full; "
                                         "use a larger --pool\n", rank);
                warned = true;
            }
            if (engine.idle()) break;
        }
        stop_phase(COMPUTE);
        if (timing) MPI_Barrier(comm);
        stop_phase(IDLE);

        // Phase 2: incumbent synchronization. The process of lowest rank that found
        // the best assignment sends it to the master.
        longint UB = search.UB;
        MPI_Allreduce(MPI_IN_PLACE, &UB, 1, MPI_LONG_LONG, MPI_MIN, comm);
        if (UB < UB_before) {
            int source = search.UB == UB ? rank : size;
            MPI_Allreduce(MPI_IN_PLACE, &source, 1, MPI_INT, MPI_MIN, comm);
            if (source != 0) {
                if (rank == source) world.send(0, TAG_SOLUTION, search.best);
                if (master)         world.recv(source, TAG_SOLUTION, search.best);
            }
            search.UB = UB;
        }
        stop_phase(SYNC);

        // Phase 3: work sharing. The search ends when every pool is empty. A process
        // whose iterate pool is full publishes the opposite of its pool size.
        std::vector<int> sizes(size);
        const int pool_size = full ? -(int)search.pool.size() : (int)search.pool.size();
        MPI_Allgather(&pool_size, 1, MPI_INT, sizes.data(), 1, MPI_INT, comm);
        const bool done = std::all_of(sizes.begin(), sizes.end(), [](int s) { return s == 0; });

        // Sharing work frees slots. Without a transfer, full processes cannot continue.
        const bool blocked = !done
            && std::all_of(sizes.begin(), sizes.end(), [](int s) { return s <= 0; });
        for (int& s : sizes) s = std::abs(s);
        const std::vector<Transfer> plan = transfer_plan(sizes);
        if (blocked && plan.empty()) {
            if (master)
                std::fprintf(stderr, "Error: all iterate pools are full; use a larger --pool\n");
            return 2;
        }

        for (const Transfer& t : plan) {
            if (rank == t.from) {
                // The oldest subproblems are the shallowest.
                std::pair<std::vector<Node>, std::vector<float>> work;
                work.first.assign(search.pool.begin(), search.pool.begin() + t.count);
                search.pool.erase(search.pool.begin(), search.pool.begin() + t.count);
                work.second = engine.export_iterates(work.first);
                world.send(t.to, TAG_WORK, work);
                sent += t.count;
            }
            if (rank == t.to) {
                std::pair<std::vector<Node>, std::vector<float>> work;
                world.recv(t.from, TAG_WORK, work);
                if (!engine.import_iterates(work.first, work.second)) {
                    std::fprintf(stderr, "Error: the iterate pool of process %d is full; "
                                         "use a larger --pool\n", rank);
                    MPI_Abort(comm, 2);
                }
                search.pool.insert(search.pool.end(), work.first.begin(), work.first.end());
                received += t.count;
            }
        }
        stop_phase(SHARE);

        if (logging) {
            const Engine::Measures& after = engine.measures();
            const long long children = after.children - before.children;
            const double mean_depth  = children ? (double)(after.depth_sum - before.depth_sum) / children
                                                : 0.0;
            log << round << ',' << pool_before << ',' << after.batches - before.batches << ','
                << children << ',' << mean_depth << ',' << after.kernel_ms - before.kernel_ms;
            for (double t : phase) log << ',' << t;
            log << ',' << sent << ',' << received << '\n';
        }
        if (done) break;
    }

    // Results of all processes, gathered by the master.
    world.barrier();
    unsigned long long bounded = 0;
    MPI_Reduce(&search.bounded, &bounded, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, comm);
    std::vector<unsigned long long> stats = engine.statistics(), all_stats(stats.size());
    MPI_Reduce(stats.data(), all_stats.data(), (int)stats.size(), MPI_UNSIGNED_LONG_LONG,
               MPI_SUM, 0, comm);
    double shares[NUM_PHASES] = {};
    MPI_Reduce(total, shares, NUM_PHASES, MPI_DOUBLE, MPI_SUM, 0, comm);
    size_t mem_free = 0, mem_total = 0;
    GPU_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
    long long usage[2] = {engine.peak_slots(), (long long)(mem_total - mem_free)}, max_usage[2] = {};
    MPI_Reduce(usage, max_usage, 2, MPI_LONG_LONG, MPI_MAX, 0, comm);
    engine.release();
    const double time = MPI_Wtime() - begin;

    if (master) {
        if (search.best.empty()) search.best = initial;
        std::printf("status:               complete\n");
        print_result(search.UB, !search.best.empty(), bounded, time);
        print_memory(max_usage[0], engine.slots(), n, (size_t)max_usage[1], mem_total);
        print_statistics(all_stats);
        if (timing) {
            const double sum = shares[COMPUTE] + shares[IDLE] + shares[SYNC] + shares[SHARE];
            std::printf("compute:              %.1f %%\n", 100.0 * shares[COMPUTE] / sum);
            std::printf("idle:                 %.1f %%\n", 100.0 * shares[IDLE]    / sum);
            std::printf("incumbent sync.:      %.1f %%\n", 100.0 * shares[SYNC]    / sum);
            std::printf("work sharing:         %.1f %%\n", 100.0 * shares[SHARE]   / sum);
        }
        if (!opts.out.empty() && !search.best.empty())
            save_solution(opts.out, search.UB, search.best);
    }
    if (logging) {
        std::ostringstream name;
        name << opts.round_log << "_rank" << std::setw(4) << std::setfill('0') << rank << ".csv";
        std::ofstream file(name.str());
        file << log.str();
        if (!file) std::fprintf(stderr, "Error: cannot write %s\n", name.str().c_str());
    }
    return 0;
}
