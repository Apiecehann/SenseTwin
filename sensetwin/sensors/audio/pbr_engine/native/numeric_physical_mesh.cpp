// Label connected mesh components with a disjoint-set forest.
#include "numeric_physical.hpp"
#include <numeric>
#include <vector>

namespace pbr::physical {
namespace {
using Forest = std::vector<int>;

int root(Forest &parents, int i) {
    while (parents[i] != i) {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    return i;
}

bool vertex(double i, int count) {
    return in_range(i, 0, count - 1) && std::trunc(i) == i;
}

int components(Job j, double *out) {
    auto valid_index = [&](double i) { return vertex(i, j.n_output); };
    if (!all_true({j.n_params == 0, j.n_input%2 == 0,
            std::all_of(j.input, j.input + j.n_input, valid_index)}))
        return -1;
    Forest parents(j.n_output);
    std::iota(parents.begin(), parents.end(), 0);
    for (int i = 0; i < j.n_input; i += 2) {
        const auto pair = j.input + i;
        parents[root(parents, int(pair[0]))] = root(parents, int(pair[1]));
    }
    std::transform(parents.begin(), parents.end(), out,
                   [&](int i) { return root(parents, i); });
    return 0;
}

NumericRegistration labels(748, components);
}  // namespace
}  // namespace pbr::physical
