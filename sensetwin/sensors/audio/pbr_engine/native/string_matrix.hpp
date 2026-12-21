// Compact column indices for fixed sparse rows. All products use FP64.
#pragma once
#include <algorithm>
#include "string_layout.hpp"

namespace pbr::strings {

constexpr int width = max_dof + max_strings;

struct Rows {
    const double *data;
    int stride;
    uint8_t columns[3*max_spans][width], count[3*max_spans]{};

    Rows(const double *values, int rows, int size)
        : data(values), stride(size) {
        for (int i = 0; i < rows; ++i) index(i);
    }

    void index(int i) {
        for (int j = 0; j < stride; ++j)
            if (data[i*stride + j] != 0)
                columns[i][count[i]++] = static_cast<uint8_t>(j);
    }

    double product(int i, const double *v) const {
        double sum = 0;
        const auto row = data + i * stride;
        for (int k = 0; k < count[i]; ++k) {
            const auto j = columns[i][k];
            sum += row[j] * v[j];
        }
        return sum;
    }

    void add(int i, double scale, double *v) const {
        const auto row = data + i * stride;
        for (int k = 0; k < count[i]; ++k) {
            const auto j = columns[i][k];
            v[j] += scale * row[j];
        }
    }
};

// Cholesky factor in interior-first order with separate diagonal.
struct Factor {
    int n, modes;
    Rows lower;
    const double *diagonal;

    Factor(const double *values, int size, int m)
        : n(size), modes(m), lower(values, n, n),
          diagonal(values + n*n) {}

    void solve(double *x) const {
        std::rotate(x, x + modes, x + n);
        for (int i = 0; i < n; ++i)
            x[i] = (x[i] - lower.product(i, x)) / diagonal[i];
        for (int i = n - 1; i >= 0; --i) {
            x[i] /= diagonal[i];
            lower.add(i, -x[i], x);
        }
        std::rotate(x, x + n - modes, x + n);
    }
};

}  // namespace pbr::strings
