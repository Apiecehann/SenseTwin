#pragma once
#include "response_drive.hpp"
#include "response_force.hpp"

namespace pbr::response {

struct Decay {
    int m, n;
    Data body, coupling, local, inverse, schur, rhs, change;

    Decay(Reader& r, int modes, int size)
        : m(modes), n(size-m), body(r.load(m*m)),
          coupling(r.load(m*n)), local(r.load(n)),
          inverse(r.load(n)), schur(r.load(m*m)),
          rhs(m), change(m) {
        for (int i = 0; i < n; ++i) eliminate(i);
    }

    void eliminate(int i) {
        double *row = &coupling[m*i];
        for (int a = 0; a < m; ++a)
            for (int b = 0; b < m; ++b)
                body[a*m+b] -= row[a]*row[b]*inverse[i];
        normalize(i, row);
    }

    void normalize(int i, double *row) {
        for (int a = 0; a < m; ++a) row[a] *= inverse[i];
        local[i] *= inverse[i];
    }

    double apply(double *v) {
        project(body, v, rhs.data(), m, m);
        for (int i = 0; i < n; ++i)
            add(rhs.data(), v[i+m], &coupling[m*i], m);
        project(schur, rhs.data(), change.data(), m, m);
        double heat = 0;
        for (int i = 0; i < m; ++i) {
            rhs[i] = v[i]-change[i];
            heat += 2*rhs[i]*change[i];
            v[i] -= 2*change[i];
        }
        return heat + local_heat(v);
    }

    double local_heat(double *v) const {
        double heat = 0;
        for (int i = 0; i < n; ++i) {
            double h = local[i]*v[i+m] + dot(rhs.data(), &coupling[m*i], m);
            heat += 2*(v[i+m]-h)*h;
            v[i+m] -= 2*h;
        }
        return heat;
    }
};

struct Motion {
    int n, m, count, parts;
    double dt;
    Data shear, sine, scale, q, v;
    Decay damping;
    Data position, force, gradient, offset, travel, g;
    std::vector<Wire> wires;
    double heat{};
    const double *spring{};
    double reference{};
    Data axial = Data(n);

    static int size(Reader& r, Dimensions d) {
        require(r.value() == d.dof && r.value() == d.modes);
        return d.dof;
    }

    Motion(Reader r, Dimensions d, int steps)
        : n(size(r,d)), m(d.modes), count(d.count), parts(steps),
          dt(r.value()), shear(r.load(n)), sine(r.load(n)),
          scale(r.load(n)), q(r.load(n)), v(r.load(n)), damping(r,m,n),
          position(n), force(n), gradient(n), offset(n), travel(count),
          g(n) {
        require(dt == strings::dt/steps);
        int start = m;
        for (int i = 0; i < count; ++i) {
            wires.emplace_back(r, start, m, n-start);
            start += 3*(wires.back().n-1);
        }
        require(start == n && !r.left);
        initialize();
        prepare();
    }

    bool free_mode(int i) const {
        return scale[i] == 1. && shear[i] == dt/4 && sine[i] == 0.;
    }

    void initialize() {
        for (int i = 0; i < n; ++i) {
            require(scale[i] > 0);
            g[i] = free_mode(i) ? dt/2 : sine[i]/scale[i];
            position[i] = q[i]/scale[i];
        }
    }

    void center(const double *nut, const double *input) {
        if (spring) reference = dot(spring, position.data(), m);
        int j = 0;
        for (const auto& w : wires) {
            double x = (*nut++ + *input++)*0.5;
            travel[j++] = x;
            for (int i = 0; i < w.n-1; ++i) {
                int k = w.offset+i;
                axial[k] = force[k];
                offset[k] = axial[k]-w.ea*x*w.back[i]/w.h;
            }
        }
    }

    void harmonic(const Data& external) {
        for (int i = 0; i < n; ++i) {
            q[i] += shear[i]*v[i];
            v[i] += g[i]*(offset[i]+external[i])-sine[i]*q[i];
            q[i] += shear[i]*v[i];
        }
    }

    void evaluate(const double *nut) {
        for (int i = 0; i < n; ++i) position[i] = q[i]/scale[i];
        std::fill_n(force.data(), m, 0.);
        for (auto& w : wires) {
            w.gradients(position.data(), w.strain.data());
            w.strain[0] += *nut++ / w.h;
            w.nonlinear();
            w.scatter(position.data(), force.data());
        }
    }

    // The axial drive is already in the harmonic offset. Only the
    // first span's lateral tractions change with prescribed travel.
    void boundary(const double *nut) {
        kick(dt/6);
        int i = 0;
        for (const auto& w : wires) {
            double shift = (travel[i++]-*nut++)/w.h;
            double delta = w.ea*shift;
            require(w.load()+delta > 0);
            for (int a = 1; a < 3; ++a)
                add(v.data()+w.local(a), -dt/6*delta*w.strain[a*w.n],
                    w.back.data(), w.n-1);
        }
    }

    void kick(double duration) {
        add(v.data(), duration, force.data(), n);
        add(v.data(), -duration, axial.data(), n);
        if (spring) compress(v, duration);
    }

    // Opening pressure is already included in the held external load.
    void compress(Data& dst, double duration) const {
        double delta = reference - dot(spring, position.data(), m);
        add(dst.data(), duration*delta, spring, m);
    }

    void middle() {
        add(force.data(), -1., axial.data(), n);
        std::fill_n(gradient.data(), m, 0.);
        if (spring) {
            compress(force, 1.);
            double change = -dot(spring, force.data(), m);
            add(gradient.data(), change, spring, m);
        }
        for (auto& w : wires) {
            w.gradients(force.data(), w.direction.data());
            w.tangent();
            w.scatter(force.data(), gradient.data());
        }
        for (int i = 0; i < n; ++i) {
            double f = force[i] + dt*dt/24*gradient[i];
            v[i] += (2*dt/3)*f;
        }
    }

    // T is affine in nut travel at fixed q. Two half moves around a
    // fixed midpoint evolution give the endpoint mean exactly.
    void effort(double *out) const {
        for (const auto& w : wires) *out++ += .5*w.load();
    }

    // A relative tension perturbation of 1e-4 shifts pitch by
    // approximately 0.087 cent under square-root tension scaling.
    bool refine(const double *nut, const double *end) const {
        for (const auto& w : wires) {
            double strain = std::abs(*nut++ - *end++)/w.h;
            if (w.perturbation(strain) > 1e-4) return true;
        }
        return false;
    }

    Data small_shear = Data(n), small_sine = Data(n), small_g = Data(n);
    int cycles = 1;

    void prepare() {
        double omega = *std::max_element(scale.begin(), scale.end());
        while (omega*dt/cycles > .25 && cycles < 64) cycles *= 2;
        coefficients(dt/cycles);
    }

    void coefficients(double h) {
        for (int i = 0; i < n; ++i) {
            if (free_mode(i)) {
                small_shear[i] = h/4;
                small_g[i] = h/2;
                continue;
            }
            double t = scale[i]*h/4;
            small_shear[i] = std::tan(t);
            small_sine[i] = std::sin(2*t);
            small_g[i] = small_sine[i]/scale[i];
        }
    }

    void swap_step() {
        shear.swap(small_shear);
        sine.swap(small_sine);
        g.swap(small_g);
    }

    void decay() { heat += damping.apply(v.data()); }
};

}  // namespace pbr::response
