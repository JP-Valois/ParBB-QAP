// Constants, command-line options, instance files, and reports.
#pragma once

#include <limits>
#include <string>
#include <vector>

using longint = long long;

// Largest instance size, fixed at compile time (make SIZEMAX=n).
#ifndef SIZEMAX
#define SIZEMAX 32
#endif
constexpr int sizeMax   = SIZEMAX;
constexpr int sizeMaxSq = sizeMax * sizeMax;
static_assert(sizeMax <= 127, "locations are stored as 8-bit integers");

constexpr longint INF = std::numeric_limits<longint>::max();

// Default thread-block size: one NVIDIA warp, or four AMD wavefronts.
#ifdef USE_HIP
constexpr int DEFAULT_BLOCK = 256;
#else
constexpr int DEFAULT_BLOCK = 32;
#endif

enum class Order { Standard, Prioritized };

struct Options
{
    std::string inst;                     // instance file
    std::string out;                      // solution file (empty: none)
    std::string ub = "greedy";            // initial incumbent: greedy, inf, or a value
    Order order_fac = Order::Prioritized;
    Order order_loc = Order::Prioritized;

    int    fw_iter  = 15;                 // Frank-Wolfe iteration limit
    double fw_tol   = 1e-5;               // Frank-Wolfe convergence tolerance
    int    sinkhorn = 5;                  // Sinkhorn sweeps of the warm start

    int    batch = 50000;                 // batch capacity
    int    pool  = 500000;                // slots of the iterate pool
    int    block = DEFAULT_BLOCK;         // thread-block size
    double rho   = 50.0;                  // synchronization workload factor

    bool   warm_start    = true;          // components of the bounding engine
    bool   host_iterates = false;
    bool   parent_cache  = true;
    bool   double_buffer = true;

    double      time_limit = 0.0;         // seconds (0: none)
    bool        root_bound = false;       // compute the root bound only
    bool        profile    = false;       // time breakdown of the multi-pool scheme
    std::string round_log;                // prefix of the round logs (empty: none)
};

// Parses the command line of the single-GPU (mpi = false) or multi-GPU driver.
// Errors are printed only if verbose is set.
Options parse_options(int argc, char** argv, bool mpi, bool verbose = true);

// Reads an instance in the QAPLIB format: n, the flow matrix, the distance matrix,
// with nonnegative integer entries.
void read_instance(const std::string& path, int& n,
                   std::vector<int>& F, std::vector<int>& D);

void print_parameters(const Options& opts, int n, longint UB,
                      const std::string& gpu, int processes = 0);

void print_result(longint UB, bool found, unsigned long long bounded, double seconds);

void save_solution(const std::string& path, longint cost, const std::vector<int>& assignment);
