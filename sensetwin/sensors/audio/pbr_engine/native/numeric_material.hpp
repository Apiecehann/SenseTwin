#pragma once
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <Eigen/Geometry>

static_assert(EIGEN_WORLD_VERSION == 3 && EIGEN_MAJOR_VERSION == 4
              && EIGEN_MINOR_VERSION == 0);

namespace pbr::material {
using Job = const PbrNumericJob &;
using V = Eigen::Vector3d;
using Q = Eigen::Quaterniond;
using Mat = Eigen::Matrix<double,4,4,Eigen::RowMajor>;
using Matrix = Eigen::Matrix<double,3,3,Eigen::RowMajor>;

inline bool layout(Job j, int p, int n, int m) {
    return all_true({j.n_params == p, j.n_input == n, j.n_output == m,
                     finite_array(j.params,j.n_params),
                     finite_array(j.input,j.n_input)});
}

inline Q rotation(const double *q) {
    return Q(q[0],q[1],q[2],q[3]);
}
}
