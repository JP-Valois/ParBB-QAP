#include "heuristics.hpp"

#include <algorithm>
#include <numeric>


longint objective(const std::vector<int>& F, const std::vector<int>& D, int n,
                  const std::vector<int>& assignment)
{
    longint cost = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            cost += (longint)F[i*n + j] * D[assignment[i]*n + assignment[j]];
    return cost;
}


std::vector<int> ordering_queue(const std::vector<int>& W, int n,
                                Order order, bool descending)
{
    std::vector<int> queue(n);
    std::iota(queue.begin(), queue.end(), 0);
    if (order == Order::Standard) return queue;

    // Residual interaction of each index, in both directions.
    std::vector<longint> residual(n, 0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            residual[i] += (longint)W[i*n + j] + W[j*n + i];

    std::vector<char> peeled(n, 0);
    for (int k = 0; k < n; ++k) {
        int next = -1;
        for (int i = 0; i < n; ++i)
            if (!peeled[i] && (next < 0 || residual[i] < residual[next])) next = i;
        queue[k]     = next;
        peeled[next] = 1;
        for (int i = 0; i < n; ++i)
            residual[i] -= (longint)W[i*n + next] + W[next*n + i];
    }
    if (descending) std::reverse(queue.begin(), queue.end());
    return queue;
}


// Assigns the facilities in the order of the queue, each to the location that
// minimizes the partial cost, for every location of the first facility.
static longint greedy(const std::vector<int>& F, const std::vector<int>& D, int n,
                      const std::vector<int>& queue_fac, std::vector<int>& best)
{
    longint best_cost = INF;
    for (int first = 0; first < n; ++first) {
        std::vector<int>  assignment(n, -1);
        std::vector<char> available(n, 1);
        assignment[queue_fac[0]] = first;
        available[first] = 0;

        for (int p = 1; p < n; ++p) {
            const int fac = queue_fac[p];
            int     best_loc      = -1;
            longint best_increase = INF;
            for (int loc = 0; loc < n; ++loc) {
                if (!available[loc]) continue;
                longint increase = 0;
                for (int q = 0; q < p; ++q) {
                    const int i = queue_fac[q];
                    increase += (longint)F[i*n + fac] * D[assignment[i]*n + loc]
                              + (longint)F[fac*n + i] * D[loc*n + assignment[i]];
                }
                if (increase < best_increase) {
                    best_loc      = loc;
                    best_increase = increase;
                }
            }
            assignment[fac] = best_loc;
            available[best_loc] = 0;
        }

        const longint cost = objective(F, D, n, assignment);
        if (cost < best_cost) {
            best      = assignment;
            best_cost = cost;
        }
    }
    return best_cost;
}


// Swaps pairs of locations as long as a swap decreases the cost.
static longint local_search(const std::vector<int>& F, const std::vector<int>& D, int n,
                            std::vector<int>& pi, longint cost)
{
    bool improved = true;
    while (improved) {
        improved = false;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                const int a = pi[i], b = pi[j];
                longint delta = (longint)(F[i*n + i] - F[j*n + j]) * (D[b*n + b] - D[a*n + a])
                              + (longint)(F[i*n + j] - F[j*n + i]) * (D[b*n + a] - D[a*n + b]);
                for (int k = 0; k < n; ++k) {
                    if (k == i || k == j) continue;
                    delta += (longint)(F[i*n + k] - F[j*n + k]) * (D[b*n + pi[k]] - D[a*n + pi[k]])
                           + (longint)(F[k*n + i] - F[k*n + j]) * (D[pi[k]*n + b] - D[pi[k]*n + a]);
                }
                if (delta < 0) {
                    std::swap(pi[i], pi[j]);
                    cost += delta;
                    improved = true;
                }
            }
    }
    return cost;
}


longint greedy_2opt(const std::vector<int>& F, const std::vector<int>& D, int n,
                    const std::vector<int>& queue_fac, std::vector<int>& assignment)
{
    const longint cost = greedy(F, D, n, queue_fac, assignment);
    return local_search(F, D, n, assignment, cost);
}
