// Subproblems of the search tree, and the records exchanged with the GPU.
#pragma once

#include <cstdint>
#include <type_traits>

#include "utils.hpp"

struct Node
{
    int8_t  mapping[sizeMax];      // location of each facility (-1: unassigned)
    int8_t  available[sizeMax];    // 1 if the location is free
    int8_t  depth;                 // number of assigned facilities
    int32_t slot;                  // slot of its final iterate (-1: not bounded)
    float   redCosts[sizeMax];     // reduced costs of the next branching facility
    double  boundLast;             // bound of the last iterate, without the fixed cost
    longint fixedCost;             // cost of the assigned part
    longint lb;                    // lower bound

    static Node root(int n)
    {
        Node node{};
        for (int i = 0; i < n; ++i) {
            node.mapping[i]   = -1;
            node.available[i] = 1;
        }
        node.slot = -1;
        return node;
    }
};

// Input of the bounding kernel. The indices of the parent (-1: none) are positions
// among its unassigned facilities and available locations.
struct NodeIn
{
    int8_t  mapping[sizeMax];
    int8_t  available[sizeMax];
    int8_t  depth;
    int8_t  parentFac;             // facility and location assigned by the branching
    int8_t  parentLoc;
    int8_t  nextFac;               // position of the next branching facility (-1: none)
    int32_t cacheIdx;              // entry of the parent in the parent cache
    int32_t parentSlot;            // slot of the first iterate (-1: cold start)
    int32_t slot;                  // slot that receives the final iterate
};

// Output of the bounding kernel, in addition to the bound.
struct NodeOut
{
    float   redCosts[sizeMax];
    double  boundLast;
    longint fixedCost;
};

static_assert(std::is_trivially_copyable<Node>::value,    "Node must be trivially copyable");
static_assert(std::is_trivially_copyable<NodeIn>::value,  "NodeIn must be trivially copyable");
static_assert(std::is_trivially_copyable<NodeOut>::value, "NodeOut must be trivially copyable");
