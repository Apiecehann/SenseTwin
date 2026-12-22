// LP64 LAPACKE symbols exported by the pinned OpenBLAS distribution.
#pragma once

extern "C" {
void scipy_openblas_set_num_threads(int);
void scipy_cblas_dgemm(int, int, int, int, int, int, double,
                       const double *, int, const double *, int,
                       double, double *, int);
int scipy_LAPACKE_dsygvd(int, int, char, char, int, double *, int,
                         double *, int, double *);
int scipy_LAPACKE_dgesdd(int, char, int, int, double *, int, double *,
                         double *, int, double *, int);
}

namespace pbr::graph {
inline void single_thread() {
    static const bool ready = (scipy_openblas_set_num_threads(1), true);
    (void)ready;
}
}  // namespace pbr::graph
