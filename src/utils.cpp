#include "utils.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

static const char* USAGE =
R"(
Usage: %s --inst <file> [options]

Search
  --ub <greedy|inf|value>   initial incumbent cost                (greedy)
  --order-fac <prio|std>    order of the facilities               (prio)
  --order-loc <prio|std>    order of the locations                (prio)
  --out <file>              write the solution to a file

Bound
  --fw-iter <int>           Frank-Wolfe iteration limit           (15)
  --fw-tol <real>           Frank-Wolfe convergence tolerance     (1e-5)
  --sinkhorn <int>          Sinkhorn sweeps of the warm start     (5)

GPU
  --batch <int>             batch capacity, in subproblems        (50000)
  --pool <int>              slots of the iterate pool             (500000)
  --block <int>             thread-block size                     (%d)

Ablation
  --no-warm-start           cold start of the Frank-Wolfe iterations
  --host-iterates           transfer the iterates at every batch
  --no-parent-cache         recompute the data shared by siblings
%s)";

static const char* USAGE_SINGLE =
R"(  --no-double-buffer        process one batch at a time

Measurements
  --time-limit <seconds>    stop the search after this time
  --root-bound              compute the root bound only
)";

static const char* USAGE_MPI =
R"(
Multi-pool scheme
  --rho <real>              synchronization workload factor       (50)

Measurements
  --profile                 print the time breakdown
  --round-log <prefix>      write one line per round to <prefix>_rank<r>.csv
)";


Options parse_options(int argc, char** argv, bool mpi, bool verbose)
{
    Options opts;

    auto fail = [&](const std::string& message) {
        if (verbose) {
            std::fprintf(stderr, "Error: %s\n", message.c_str());
            std::fprintf(stderr, USAGE, argv[0], DEFAULT_BLOCK, mpi ? USAGE_MPI : USAGE_SINGLE);
        }
        std::exit(1);
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto text = [&]() -> std::string {
            if (i + 1 >= argc) fail(arg + " requires a value");
            return argv[++i];
        };
        auto real = [&](double min) {
            const std::string s = text();
            size_t end = 0;
            double value = 0.0;
            try { value = std::stod(s, &end); } catch (const std::exception&) { end = 0; }
            if (end == 0 || end != s.size() || !std::isfinite(value) || value < min)
                fail("invalid value '" + s + "' for " + arg);
            return value;
        };
        auto integer = [&]() {
            const double value = real(1.0);
            if (value > std::numeric_limits<int>::max() || value != (int)value)
                fail(arg + " requires an integer");
            return (int)value;
        };
        auto order = [&]() {
            const std::string s = text();
            if (s != "prio" && s != "std") fail("invalid value '" + s + "' for " + arg);
            return s == "prio" ? Order::Prioritized : Order::Standard;
        };

        if      (arg == "--inst")             opts.inst          = text();
        else if (arg == "--out")              opts.out           = text();
        else if (arg == "--ub")               opts.ub            = text();
        else if (arg == "--order-fac")        opts.order_fac     = order();
        else if (arg == "--order-loc")        opts.order_loc     = order();
        else if (arg == "--fw-iter")          opts.fw_iter       = integer();
        else if (arg == "--fw-tol")           opts.fw_tol        = real(0.0);
        else if (arg == "--sinkhorn")         opts.sinkhorn      = integer();
        else if (arg == "--batch")            opts.batch         = integer();
        else if (arg == "--pool")             opts.pool          = integer();
        else if (arg == "--block")            opts.block         = integer();
        else if (arg == "--no-warm-start")    opts.warm_start    = false;
        else if (arg == "--host-iterates")    opts.host_iterates = true;
        else if (arg == "--no-parent-cache")  opts.parent_cache  = false;
        else if (arg == "--no-double-buffer" && !mpi) opts.double_buffer = false;
        else if (arg == "--time-limit"       && !mpi) opts.time_limit    = real(0.0);
        else if (arg == "--root-bound"       && !mpi) opts.root_bound    = true;
        else if (arg == "--rho"              &&  mpi) opts.rho           = real(0.1);
        else if (arg == "--profile"          &&  mpi) opts.profile       = true;
        else if (arg == "--round-log"        &&  mpi) opts.round_log     = text();
        else fail("unknown option " + arg);
    }

    if (opts.inst.empty()) fail("--inst is required");
    if (opts.ub != "greedy" && opts.ub != "inf") {
        size_t end = 0;
        try { std::stoll(opts.ub, &end); } catch (const std::exception&) { end = 0; }
        if (end == 0 || end != opts.ub.size()) fail("invalid value '" + opts.ub + "' for --ub");
    }
    return opts;
}


void read_instance(const std::string& path, int& n,
                   std::vector<int>& F, std::vector<int>& D)
{
    auto fail = [&](const std::string& message) {
        std::cerr << "Error: " << path << ": " << message << std::endl;
        std::exit(1);
    };

    std::ifstream file(path);
    if (!file) fail("cannot open the file");
    if (!(file >> n) || n < 2) fail("invalid instance size");
    if (n > sizeMax)
        fail("size " + std::to_string(n) + " exceeds the compiled limit of "
             + std::to_string(sizeMax) + "; rebuild with SIZEMAX=" + std::to_string(n));

    // The entries are read one by one, whatever the line breaks.
    for (std::vector<int>* M : {&F, &D}) {
        M->resize((size_t)n * n);
        for (int& entry : *M)
            if (!(file >> entry) || entry < 0)
                fail("two n x n matrices of nonnegative integers expected");
    }
    std::string extra;
    if (file >> extra) fail("unexpected data after the two matrices");
}


void print_parameters(const Options& opts, int n, longint UB,
                      const std::string& gpu, int processes)
{
    auto name = [](Order order) { return order == Order::Prioritized ? "prioritized" : "standard"; };

    std::printf("instance:             %s (n = %d)\n", opts.inst.c_str(), n);
    if (processes > 0)
        std::printf("processes:            %d, one GPU each\n", processes);
    std::printf("GPU:                  %s\n", gpu.c_str());
    std::printf("order of facilities:  %s\n", name(opts.order_fac));
    std::printf("order of locations:   %s\n", name(opts.order_loc));
    std::printf("initial incumbent:    %s%s\n", UB == INF ? "inf" : std::to_string(UB).c_str(),
                opts.ub == "greedy" ? " (greedy + 2-opt)" : "");
    std::printf("Frank-Wolfe:          %d iterations, tolerance %g, %d Sinkhorn sweeps\n",
                opts.fw_iter, opts.fw_tol, opts.sinkhorn);
    std::printf("batch capacity:       %d (thread blocks of %d)\n", opts.batch, opts.block);
    std::printf("iterate pool:         %d slots\n", opts.pool);
    if (processes > 0)
        std::printf("workload factor:      %g\n", opts.rho);
    if (!opts.warm_start)     std::printf("disabled:             Frank-Wolfe warm start\n");
    if (opts.host_iterates)   std::printf("emulated:             iterates stored on the host\n");
    if (!opts.parent_cache)   std::printf("disabled:             parent cache\n");
    if (!opts.double_buffer)  std::printf("disabled:             double buffering\n");
    if (opts.time_limit > 0)  std::printf("time limit:           %g s\n", opts.time_limit);
    std::printf("\n");
    std::fflush(stdout);
}


void print_result(longint UB, bool found, unsigned long long bounded, double seconds)
{
    if (found) std::printf("best cost:            %lld\n", UB);
    else       std::printf("best cost:            none below the initial incumbent\n");
    std::printf("bounded nodes:        %llu\n", bounded);
    std::printf("time (s):             %.4f\n", seconds);
}


void save_solution(const std::string& path, longint cost, const std::vector<int>& assignment)
{
    std::ofstream file(path);
    file << assignment.size() << " " << cost << "\n";
    for (size_t i = 0; i < assignment.size(); ++i)
        file << assignment[i] + 1 << (i + 1 < assignment.size() ? " " : "\n");
    if (!file) std::cerr << "Error: cannot write " << path << std::endl;
}
