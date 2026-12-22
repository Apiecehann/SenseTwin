#pragma once
#include "response_ports.hpp"

namespace pbr::response {

struct Solve : Ports {
    using Ports::Ports;
    Data last = Data(n), checkpoint = Data(n);

    bool stiff{};

    void central_kick() {
        if (parts == 2 || stiff) middle();
        else kick(2*dt/3);
    }

    void substep() {
        if (stats) ++stats[0];
        kick(dt/6);
        harmonic(external);
        evaluate(travel.data());
        central_kick();
        harmonic(external);
        evaluate(travel.data());
        kick(dt/6);
    }

    void interval() {
        decay();
        if (stiff) {
            swap_step();
            dt /= cycles;
            for (int i = 0; i < cycles; ++i) substep();
            dt *= cycles;
            swap_step();
        } else substep();
        decay();
    }

    void integrate() {
        if (stats) ++stats[interval_trials];
        reset();
        evaluate(travel.data());
        for (int i = 0; i < parts; ++i) interval();
    }

    void full(const double *end) {
        clear_loads();
        for (int i = 0; i < 40; ++i) {
            loads();
            integrate();
            if (update() < 1e-12) return evaluate(end);
        }
        throw Invalid{};
    }

    void trial() {
        if (stats) {
            ++stats[0];
            ++stats[interval_trials];
            ++stats[reduced_trials];
        }
        q = start;
        v = checkpoint;
        harmonic(external);
        evaluate(travel.data());
        kick(2*dt/3);
        harmonic(external);
        for (int i = 0; i < n; ++i) position[i] = q[i]/scale[i];
    }

    // Frozen midpoint kicks cancel in this linear response difference.
    void correct() {
        for (int i = 0; i < n; ++i) {
            double change = external[i]-last[i];
            q[i] += scale[i]*r[i]*change;
            v[i] += vv[i]*change;
        }
    }

    bool reduced(const double *nut, const double *end) {
        heat = 0;
        decay();
        boundary(nut);
        checkpoint = v;
        clear_loads();
        loads();
        return refresh(end);
    }

    bool refresh(const double *end) {
        for (int j = 0; j < 8; ++j) {
            trial();
            Vec before = contact.force;
            bool converged = ports();
            if (!needs_refresh(converged, before))
                return finalize(converged, end);
        }
        return reject(refresh_limit);
    }

    bool reject(Diagnostic reason) {
        if (stats) stats[reason] = 1.;
        return false;
    }

    bool finalize(bool converged, const double *end) {
        if (!converged) return reject(port_limit);
        return accepted(end) || reject(endpoint_residual);
    }

    bool needs_refresh(bool converged, Vec before) {
        if (!converged) return false;
        last = external;
        loads();
        return norm(contact.force-before) > 1e-10 || !stable_midpoint();
    }

    bool stable_midpoint() const {
        // Estimate the frozen midpoint displacement from air feedback.
        for (int i = 0; i < m; ++i) {
            double shift = shear[i]*g[i]*(external[i]-last[i])/scale[i];
            if (std::abs(shift) > 1e-13) return false;
        }
        return true;
    }

    bool accepted(const double *end) {
        correct();
        evaluate(end);
        boundary(end);
        decay();
        return update() < 1e-10;
    }

    void solve(const double *nut, const double *end, double *out, int mode) {
        start = q;
        initial = v;
        std::fill_n(out, count, 0.);
        effort(out);
        stiff = refine(nut, end);
        center(nut, end);
        if (parts == 2) full(end);
        else solve_free(nut, end, mode);
        effort(out);
    }

    void solve_free(const double *nut, const double *end, int mode) {
        if (mode >= 2) return force_full(end);
        if (stiff) return full(end);
        attempt(nut, end);
    }

    void attempt(const double *nut, const double *end) {
        if (!reduced(nut, end)) fallback(end);
    }

    void force_full(const double *end) {
        if (stats) stats[forced] = 1.;
        fallback(end);
    }

    void fallback(const double *end) {
        if (!stats) return full(end);
        ++stats[2];
        auto begin = Clock::now();
        full(end);
        stats[3] = elapsed(begin);
    }

    void publish(double *nut, const double *input, double *out, Air& air) {
        std::copy_n(contact.force.data(), 3, out);
        std::copy_n(body.data(), m, out+3+count);
        auto audit = out+3+count+m;
        audit[0] = strings::dot(contact.force, target-point(nut+count));
        audit[1] = 0.;
        for (int i = 0; i < count; ++i)
            audit[1] += out[3+i]*(input[i]-nut[i]);
        audit[2] = heat+contact.heat;
        audit[3] = contact.slip;
        air.advance(body.data(), audit+4);
        std::copy_n(input, count+3, nut);
    }
};

}  // namespace pbr::response
