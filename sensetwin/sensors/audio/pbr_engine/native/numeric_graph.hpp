// Row-major FP64 views shared by graph assembly jobs.
#pragma once

#include "job_numeric.hpp"
#include "pbr_common.h"
#include <Eigen/Core>

namespace pbr::graph {
using Job = const PbrNumericJob &;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using RowMatrix = Eigen::Matrix<double, -1, -1, Eigen::RowMajor>;
using Input = Eigen::Map<const RowMatrix>;
using Output = Eigen::Map<RowMatrix>;
using Values = Eigen::Map<const Vector>;
using Result = Eigen::Map<Vector>;

inline bool dimension(double n) {
    return in_range(n, 0, INT32_MAX) && n == std::trunc(n);
}

inline bool layout(Job j, int params, int dims) {
    if (j.n_params != params) return false;
    return all_true({
        std::all_of(j.params, j.params + dims, dimension),
        finite_array(j.params, params), finite_array(j.input, j.n_input)
    });
}

inline void canonical(Matrix &basis) {
    for (auto column : basis.colwise()) {
        Eigen::Index peak;
        column.cwiseAbs().maxCoeff(&peak);
        if (column[peak] < 0) column *= -1;
    }
}

constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tiny = std::numeric_limits<double>::min();
}  // namespace pbr::graph
