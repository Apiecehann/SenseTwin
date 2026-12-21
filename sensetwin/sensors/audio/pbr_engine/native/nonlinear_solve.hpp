// Solve dx = free + H f(dx) with a pivoted Newton system.
#pragma once
#include "linear_interval.hpp"
#include "nonlinear_law.hpp"

namespace pbr::nonlinear {

using linear::Values;
using linear::Modes;
using linear::dot;
using Contacts = std::vector<Contact>;

struct Matrix {
    size_t n;
    Values data;

    explicit Matrix(size_t size): n(size), data(size * size) {}
    double *operator[](size_t i) { return data.data() + n * i; }

    size_t pivot(size_t j) {
        size_t best = j;
        for (size_t i = j + 1; i < n; ++i) {
            if (std::abs((*this)[i][j]) > std::abs((*this)[best][j])) {
                best = i;
            }
        }
        return best;
    }

    void eliminate(Values &b, size_t j) {
        auto *row = (*this)[j];
        for (size_t i = j + 1; i < n; ++i) {
            auto *other = (*this)[i];
            const double r = other[j] / row[j];
            for (size_t k = j + 1; k < n; ++k) other[k] -= r * row[k];
            b[i] -= r * b[j];
        }
    }

    bool exchange(Values &b, size_t j) {
        const size_t best = pivot(j);
        auto *row = (*this)[j];
        if (best != j) {
            std::swap_ranges(row + j, row + n, (*this)[best] + j);
            std::swap(b[j], b[best]);
        }
        return std::abs(row[j]) > 0;
    }

    bool solve(Values &b) {
        for (size_t j = 0; j < n; ++j) {
            if (!exchange(b, j)) return false;
            eliminate(b, j);
        }
        return substitute(b);
    }

    bool substitute(Values &b) {
        for (size_t i = n; i-- > 0;) {
            auto *row = (*this)[i];
            for (size_t j = i + 1; j < n; ++j) b[i] -= row[j] * b[j];
            b[i] /= row[i];
        }
        return finite_array(b.data(), n);
    }
};

struct Solver {
    const double *rows;
    size_t n, m;
    Matrix h, jacobian;
    Values free, dx, force, rhs;
    std::vector<Response> result;

    explicit Solver(const PbrNonlinearIntervalJob &d)
        : rows(d.pickups), n(6ULL * d.n_links), m(d.n_modes),
          h(n), jacobian(n), free(n), dx(n), force(n), rhs(n),
          result(d.n_links) {}

    const double *pickup(size_t i) const { return rows + i * m; }

    void assemble(const Modes &modes) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                h[i][j] = h[j][i] = compliance(modes, i, j);
            }
        }
    }

    double compliance(const Modes &modes, size_t i, size_t j) const {
        double sum = 0;
        for (size_t k = 0; k < m; ++k) {
            const auto &mode = modes[k];
            sum += pickup(i)[k] * (mode.input_q / mode.mass)
                * pickup(j)[k];
        }
        return sum;
    }

    bool converged(const Contacts &contacts) {
        for (size_t a = 0; a < contacts.size(); ++a) {
            result[a] = contacts[a].apply(dx.data() + 6 * a);
            const auto &f = result[a].f;
            std::copy(f.begin(), f.end(), force.begin() + 6 * a);
        }
        return residual();
    }

    bool residual() {
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            const double add = dot(h[i], force, n);
            rhs[i] = free[i] + add - dx[i];
            const double scale = std::abs(add) + std::abs(free[i]);
            ok &= std::abs(rhs[i]) <= 2e-14 * scale + 1e-21;
        }
        return ok;
    }

    // Differentiate only the local traction map. H can be rank deficient.
    Vector derivative(const Contact &contact, size_t j) {
        const auto *local = dx.data() + j - j % 6;
        const double eps = 1.e-6 * std::max(1.e-10, std::abs(dx[j]));
        const double old = dx[j];
        dx[j] = old + eps;
        Vector column = contact.apply(local).f;
        dx[j] = old - eps;
        const auto lower = contact.apply(local).f;
        dx[j] = old;
        for (size_t k = 0; k < 6; ++k) {
            column[k] = (column[k] - lower[k]) / (2 * eps);
        }
        return column;
    }

    bool improve(const Contacts &contacts) {
        for (size_t j = 0; j < n; ++j) {
            const Vector df = derivative(contacts[j / 6], j);
            for (size_t i = 0; i < n; ++i) {
                const auto *start = h[i] + j - j % 6;
                const auto v = std::inner_product(df.begin(), df.end(),
                                                  start, 0.);
                jacobian[i][j] = double(i == j) - v;
            }
        }
        return jacobian.solve(rhs);
    }

    bool solve(const Contacts &contacts) {
        dx = free;
        int iteration = 0;
        while (!converged(contacts)) {
            if (!advance(contacts, ++iteration)) return false;
            std::transform(dx.begin(), dx.end(), rhs.begin(),
                           dx.begin(), std::plus<double>());
        }
        return true;
    }

    bool advance(const Contacts &contacts, int iteration) {
        return iteration <= 14 && improve(contacts);
    }
};

}  // namespace pbr::nonlinear
