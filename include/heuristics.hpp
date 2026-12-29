// Search-guiding heuristics: branching orders and initial incumbent.
#pragma once

#include "utils.hpp"

// Cost of a complete assignment.
longint objective(const std::vector<int>& F, const std::vector<int>& D, int n,
                  const std::vector<int>& assignment);

// Order of the indices of an interaction matrix. The prioritized order peels off
// the index of smallest residual interaction, and is reversed if descending is set.
std::vector<int> ordering_queue(const std::vector<int>& W, int n,
                                Order order, bool descending);

// Multi-start greedy construction followed by a 2-opt local search. Returns the
// cost of the assignment.
longint greedy_2opt(const std::vector<int>& F, const std::vector<int>& D, int n,
                    const std::vector<int>& queue_fac, std::vector<int>& assignment);
