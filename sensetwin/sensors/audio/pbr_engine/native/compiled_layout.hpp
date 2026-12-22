// Checked declarations and row-major storage for the response compiler.
#pragma once

#include "job_numeric.hpp"
#include <Eigen/Core>
#include <vector>

namespace pbr::compiled {
using Matrix = Eigen::Matrix<double, -1, -1, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;
struct Invalid {};

inline void check(bool ok) {
    if (!ok) throw Invalid{};
}

inline int integer(double x, int lo, int hi) {
    check(x >= lo && x <= hi);
    check(x == int(x));
    return int(x);
}

struct Source {
    const double *data;
    int left;

    const double *take(int size) {
        check(size <= left);
        data += size;
        left -= size;
        return data - size;
    }

    double scalar() { return *take(1); }

    Vector vector(int size) {
        return Eigen::Map<const Vector>(take(size), size);
    }

    Matrix matrix(int rows, int cols) {
        return Eigen::Map<const Matrix>(take(rows*cols), rows, cols);
    }
};

struct Sink {
    double *data;
    int left;

    void write(const Matrix &x) {
        check(x.size() <= left);
        std::copy_n(x.data(), x.size(), data);
        data += x.size();
        left -= int(x.size());
    }

    void values(std::initializer_list<double> items) {
        write(Eigen::Map<const Vector>(items.begin(), items.size()));
    }
};

struct Shape {
    int m, n, count, cavity, poles, ports, picked, node;
    std::vector<int> spans;

    explicit Shape(Source args) {
        m = integer(args.scalar(), 1, 4096);
        n = m;
        count = integer(args.scalar(), 1, 1365);
        cavity = integer(args.scalar(), 0, 65536);
        poles = integer(args.scalar(), 0, 512);
        ports = integer(args.scalar(), 0, 4096);
        picked = integer(args.scalar(), 0, count-1);
        node = integer(args.scalar(), 1, 1365);
        for (int i = 0; i < count; ++i) {
            spans.push_back(integer(args.scalar(), 2, 1366));
            n += 3*(spans.back()-1);
        }
        check(n <= 4096);
        check(node < spans[picked]);
        check(args.left == 0);
    }
};
}  // namespace pbr::compiled
