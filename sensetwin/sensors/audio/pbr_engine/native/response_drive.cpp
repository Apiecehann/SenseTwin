#include "response_rest.hpp"

namespace pbr::response {
namespace {

void validate(Dimensions d) {
    require(d.dof > 0);
    require(d.dof <= 4096);
    require(d.modes > 0);
    require(d.modes <= d.dof);
    require(d.count > 0);
    require(d.count <= (d.dof-d.modes)/3);
    require(d.cavity >= 0);
    require(d.cavity <= 65536);
    require(d.poles >= 0);
    require(d.poles <= max_poles);
    require(d.policy >= 0);
    require(d.policy <= 3);
    require(d.samples > 0);
}

struct Run {
    Dimensions d;
    Cursor<const double> in, copy;
    Cursor<double> storage;
    Solve coarse, fine;
    Air air;
    double *nut;
    Rest rest;
    Data impedance;

    Run(Reader a, Reader b, Dimensions dims, double *st, const double *p)
        : d(dims), in{p}, copy{p}, storage{st+d.count+3},
          coarse(a, d, 1, in), fine(b, d, 2, copy),
          air(d.modes, d.cavity, d.poles, in, storage), nut(st) {
        require(coarse.scale == fine.scale);
        compliance();
        coarse.evaluate(nut);
        if (d.policy == 0) rest.begin(coarse, air, nut);
    }

    bool single_static_mode() const {
        return air.count == 1 && air.cosine[0] == 1. && air.sine[0] == 0.;
    }

    void compliance() {
        if (!single_static_mode()) return;
        const auto c = air.coupling;
        if (dt*std::sqrt(strings::dot(c, c, d.modes)) > .25) return;
        coarse.spring = fine.spring = c;
        exterior_only();
    }

    void exterior_only() {
        impedance.resize(d.modes*d.modes);
        for (int i = 0; i < d.modes; ++i)
            for (int j = 0; j < d.modes; ++j)
                impedance[i*d.modes+j] =
                    air.impedance*air.trace[i]*air.trace[j];
        coarse.z = fine.z = impedance.data();
    }

    void refine(const double *input, double *out) {
        fine.q = coarse.start;
        fine.v = coarse.initial;
        fine.from = coarse.from;
        fine.target = coarse.target;
        fine.bias = coarse.bias;
        fine.evaluate(nut);
        fine.solve(nut, input, out+3, d.policy);
        fine.publish(nut, input, out, air);
        coarse.q = fine.q;
        coarse.v = fine.v;
        coarse.evaluate(nut);
        if (fine.stats) fine.stats[6] = 1.;
    }

    bool retry() const {
        bool entry = norm(coarse.picked()-coarse.target) < coarse.pick.radius;
        if (coarse.stats) coarse.stats[5] = entry;
        return entry && (d.policy & 1);
    }

    void advance(const double *input, double *out) {
        if (rest.row || rest.candidate) return check_rest(input, out);
        step(input, out);
    }

    void check_rest(const double *input, double *out) {
        if (!rest.eligible(coarse, nut, input)) {
            rest = {};
            return step(input, out);
        }
        if (rest.row) return rest.repeat(coarse, nut, input, out);
        step(input, out);
        rest.confirm(coarse, air, nut, out);
    }

    void step(const double *input, double *out) {
        auto& s = coarse;
        std::fill_n(s.bias.data(), s.m, 0.);
        air.reaction(s.bias.data());
        s.from = s.picked()-point(nut+d.count);
        s.target = point(input+d.count);
        if (norm(s.from) < s.pick.radius) {
            s.start = s.q;
            s.initial = s.v;
            return refine(input, out);
        }
        s.solve(nut, input, out+3, d.policy);
        if (retry()) return retry_entry(input, out);
        s.publish(nut, input, out, air);
    }

    void retry_entry(const double *input, double *out) {
        if (coarse.stats) coarse.stats[entry_retry] = 1.;
        refine(input, out);
    }

    void observe(const double *input, double *out, double *stats) {
        coarse.stats = fine.stats = stats;
        std::fill_n(stats, diagnostic_width, 0.);
        auto begin = Clock::now();
        try {
            advance(input, out);
        } catch (Crossing&) {
            stats[7] = 1.;
            throw;
        }
        stats[4] = elapsed(begin);
    }

    void process(int& i, const double *inputs, double *rows, double *stats) {
        for (; i < d.samples; ++i) {
            if (stats)
                observe(inputs, rows, stats+1LL*diagnostic_width*i);
            else advance(inputs, rows);
            inputs += d.count+3;
            rows += d.count+10+d.modes;
        }
    }

    void save(double *whole) const {
        auto q = whole+3+3*d.dof;
        std::copy_n(coarse.q.data(), d.dof, q);
        std::copy_n(coarse.v.data(), d.dof, q+d.dof);
    }
};

}  // namespace

int drive(double *whole, const double *half, int model_size,
          double *state, const double *params, const double *inputs,
          double *rows, Dimensions d, double *stats) noexcept {
    int i = 0;
    try {
        validate(d);
        require(whole);
        require(half);
        require(state);
        require(params);
        require(inputs);
        require(rows);
        Run run({whole, model_size}, {half, model_size}, d, state, params);
        run.process(i, inputs, rows, stats);
        run.save(whole);
        return 0;
    } catch (Crossing&) {
        return -i-1;
    } catch (...) {
        return i+1;
    }
}

}  // namespace pbr::response
