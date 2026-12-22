#pragma once
#include "response_motion.hpp"
#include "string_air.hpp"
#include <chrono>

namespace pbr::response {

using namespace strings;
using Clock = std::chrono::steady_clock;

struct Crossing {};

inline double elapsed(Clock::time_point start) {
    using Ns = std::chrono::duration<double, std::nano>;
    return Ns(Clock::now()-start).count();
}

inline Vec point(const double *x) { return {x[0], x[1], x[2]}; }

struct Ports : Motion {
    const double *node, *z;
    Blade pick;
    Data start, initial, external, bias, body, r, vv, free_body;
    Vec response[3]{};
    Vec from, target;
    Contact contact;
    double *stats{};

    Ports(Reader model, Dimensions d, int steps, Cursor<const double>& in)
        : Motion(model, d, steps), node(in.take(3*n)), z(in.take(m*m)),
          pick(blade(in.take(6))), start(n), initial(n), external(n),
          bias(m), body(m), r(n), vv(n), free_body(m) {
        for (int i = 0; i < n; ++i) {
            r[i] = 2*g[i]*g[i];
            vv[i] = 2*g[i]*(1-shear[i]*sine[i]);
            assemble(i);
        }
    }

    void assemble(int i) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                response[a][b] += node[a*n+i]*r[i]*node[b*n+i];
    }

    static Blade blade(const double *p) {
        return {p[0], p[1], p[2], p[3], p[4], p[5]};
    }

    Vec picked() const {
        Vec value;
        for (int i = 0; i < 3; ++i)
            value[i] = response::dot(node+i*n, position.data(), n);
        return value;
    }

    void reset() {
        q = start;
        v = initial;
        heat = 0;
    }

    void clear_loads() {
        contact = {};
        std::fill_n(body.data(), m, 0.);
    }

    double air_load(int i) const {
        return bias[i] - response::dot(z+i*m, body.data(), m);
    }

    void loads() {
        std::fill(external.begin()+m, external.end(), 0.);
        for (int i = 0; i < m; ++i) external[i] = air_load(i);
        for (int a = 0; a < 3; ++a)
            add(external.data(), contact.force[a], node+a*n, n);
    }

    double resolve(Vec next) {
        Contact trial;
        try {
            trial = pick.resolve(from, next);
        } catch (Invalid&) {
            if (std::min(norm(from), norm(next)) >= pick.radius)
                throw Crossing{};
            throw;
        }
        double err = norm(trial.force-contact.force);
        contact = trial;
        return err;
    }

    double update() {
        double error = resolve(picked()-target);
        for (int i = 0; i < m; ++i) {
            double u = (position[i]-start[i]/scale[i])/strings::dt;
            error = std::max(error, std::abs(u-body[i]));
            body[i] = u;
        }
        return error;
    }

    Vec contact_shift() const {
        Vec shift;
        for (int a = 0; a < 3; ++a)
            shift[a] = strings::dot(response[a], contact.force);
        return shift;
    }

    void air_shift(Vec& x, double sign) const {
        for (int i = 0; i < m; ++i) {
            const double offset = sign*r[i]*air_load(i);
            for (int a = 0; a < 3; ++a) x[a] += node[a*n+i]*offset;
        }
    }

    double displacement(int i) const {
        double flow = air_load(i);
        for (int a = 0; a < 3; ++a)
            flow += node[a*n+i]*contact.force[a];
        return free_body[i]+r[i]/dt*flow;
    }

    double iterate(Vec free) {
        Vec x = free+contact_shift();
        air_shift(x, 1.);
        double error = resolve(x);
        for (int i = 0; i < m; ++i) {
            double u = displacement(i);
            error = std::max(error, std::abs(u-body[i]));
            body[i] = u;
        }
        return error;
    }

    void count_port() const {
        if (stats) ++stats[1];
    }

    Vec free_position() {
        Vec free = picked()-target-contact_shift();
        air_shift(free, -1.);
        for (int i = 0; i < m; ++i)
            free_body[i] = (position[i]-start[i]/scale[i]
                            -r[i]*external[i])/dt;
        return free;
    }

    bool ports() {
        Vec free = free_position();
        for (int j = 0; j < 40; ++j) {
            count_port();
            if (iterate(free) < 1e-12) return true;
        }
        return false;
    }
};

}  // namespace pbr::response
