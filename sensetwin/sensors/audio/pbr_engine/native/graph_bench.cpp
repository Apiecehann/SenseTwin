#include "graph_kernel.hpp"
#include <chrono>

namespace graph {
template<class T, class R = T>
double simulate(const double *data, double *out, int count, int steps,
              int substeps) {
    Kernel<T, R> kernel({data}, count);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    for (int i = 0; i < steps; ++i) {
        for (int j = 0; j < substeps; ++j) kernel.step();
        kernel.save(out);
        out += 2*kernel.n+1+3*count;
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}

auto select(int precision) {
    auto run = simulate<double>;
    if (precision == 1) run = simulate<float>;
    if (precision == 2) run = simulate<double, float>;
    return run;
}
}  // namespace graph

#ifdef _WIN32
#define GRAPH_API __declspec(dllexport)
#else
#define GRAPH_API
#endif

extern "C" GRAPH_API int graph_run(const double *data, double *out,
                                  int count, int steps, int substeps,
                                  int precision, double *seconds) {
    try {
        auto run = graph::select(precision);
        *seconds = run(data, out, count, steps, substeps);
        return 0;
    } catch (...) {
        return -1;
    }
}
