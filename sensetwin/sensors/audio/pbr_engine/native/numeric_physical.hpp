#pragma once

#include "job_numeric.hpp"
#include "pbr_common.h"
#include <Eigen/Core>

namespace pbr::physical {
using Job = const PbrNumericJob &;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using RowMatrix = Eigen::Matrix<double, -1, -1, Eigen::RowMajor>;
using Input = Eigen::Map<const RowMatrix>;
using Output = Eigen::Map<RowMatrix>;

inline bool dimension(double x) {
    return in_range(x, 1, INT32_MAX) && x == std::trunc(x);
}

inline bool valid(Job j, int params, int dims) {
    if (j.n_params != params) return false;
    return all_true({
        finite_array(j.params, params), finite_array(j.input, j.n_input),
        std::all_of(j.params, j.params + dims, dimension)
    });
}
}  // namespace pbr::physical
