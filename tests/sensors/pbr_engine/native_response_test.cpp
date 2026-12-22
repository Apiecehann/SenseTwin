#include "response_motion.hpp"
#include "string_pick.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace {

using Data = std::vector<double>;

void check(bool condition) {
    if (!condition) std::abort();
}

constexpr pbr::strings::Blade pick{.00133, 360., .14, .05, 40e-6, 1.};

double stored(pbr::strings::Vec point) {
    const double c = std::max(0., pick.radius - pbr::strings::norm(point));
    const double h = pick.knee;
    if (c < h) return pick.stiffness*c*c*c/(6*h);
    return pick.stiffness*((c*c - h*c)/2 + h*h/6);
}

void pick_work(int depth, int target) {
    using namespace pbr::strings;
    Vec start{pick.radius - depth*1e-6, 0., 0.};
    Vec end{pick.radius - target*1e-6, 1e-6, 0.};
    const auto contact = pick.resolve(start, end);
    const double work = dot(contact.force, end-start);
    const double change = stored(end) - stored(start);
    check(contact.slip >= 0);
    check(contact.heat >= 0);
    check(dot(contact.force, start+end) >= 0);
    check(std::abs(work + change + contact.slip + contact.heat) < 1e-18);
}

void pick_contact() {
    constexpr int depths[]{-1, 0, 10, 40, 90};
    for (int depth : depths)
        for (int target : depths) pick_work(depth, target);
    pbr::strings::Vec a{.00130, 0., 0.}, b{.00129, 0., 0.};
    const auto loading = pick.resolve(a, b);
    const auto unloading = pick.resolve(b, a);
    check(loading.heat == unloading.heat);
    check(loading.heat > 0);
    check(loading.force[0] > unloading.force[0]);
    check(unloading.force[0] > 0);
}

// A free body mode and one two-span wire with uncoupled endpoints.
Data model(int parts) {
    double dt = 1./(48000*parts);
    Data packed{4, 1, dt};
    packed.insert(packed.end(), 4, dt/4);
    packed.insert(packed.end(), 4, 0.);
    packed.insert(packed.end(), 4, 1.);
    packed.insert(packed.end(), 8, 0.);
    packed.insert(packed.end(), 7, 0.);
    packed.insert(packed.end(), 4, 1.);
    packed.insert(packed.end(), {2, 1, 2, 10, 0, 0, 0, 0,
                                 1, -1, 1, -1, 0, 0, 0, 1, 1, 1, 1});
    return packed;
}

void zero_sine() {
    auto data = model(1);
    data[4] = 0.;
    data[13] = 2.;
    pbr::response::Dimensions dims{1, 1, 4, 0, 0, 1, 0};
    pbr::response::Motion motion({data.data(), int(data.size())}, dims, 1);
    check(motion.g[0] == motion.dt/2);
    check(motion.g[1] == 0.);
    check(motion.g[2] == 0.);
}

void projection(int width) {
    Data q{1e15, .1, -1e15, -.5, .2};
    int rows = int(q.size());
    Data basis(rows*width), expected(width), result(width);
    for (int i = 0; i < rows*width; ++i)
        basis[i] = (i%17-8)/7.;
    for (int i = 0; i < rows; ++i)
        pbr::response::add(expected.data(), q[i], &basis[i*width], width);
    pbr::response::project(basis, q.data(), result.data(), rows, width);
    check(expected == result);
}

constexpr int width = pbr::response::diagnostic_width;

struct Case {
    Data whole = model(1), half = model(2);
    Data state{0, 1.1, 0, 0, 0};
    Data params = Data(21);
    Data inputs{0, .9, 0, 0, 0, 1.1, 0, 0};
    Data rows = Data(24), stats = Data(2*width);

    Case() {
        params[1] = 1.;
        std::array<double, 6> pick{1, 1, 0, 1, .01, 0};
        std::copy(pick.begin(), pick.end(), params.begin()+13);
    }

    int run(int policy, bool observe = true, int offset = 0, int count = 2) {
        pbr::response::Dimensions d{1, 1, 4, 0, 0, count, policy};
        return pbr::response::drive(
            whole.data(), half.data(), int(whole.size()), state.data(),
            params.data(), inputs.data()+4*offset, rows.data()+12*offset,
            d, observe ? stats.data()+width*offset : nullptr);
    }
};

void entry() {
    Case a, b;
    check(a.run(0) == 0);
    check(b.run(1) == 0);
    check(a.stats[5] == 1 && b.stats[5] == 1);
    check(a.stats[6] == 0 && b.stats[6] == 1);
    check(a.stats[width+6] == 1);
    check(b.stats[width+6] == 1);
    check(b.stats[2] == 0);
    check(b.stats[10] == 1);
    check(a.stats[10] == 0);
    check(b.stats[0] == 2*b.stats[8]-b.stats[9]);
    check(b.stats[width] == 2*b.stats[width+8]);
    check(b.rows[0] < 0);
}

void split(int policy) {
    Case all, chunks;
    check(all.run(policy, false) == 0);
    check(chunks.run(policy, true, 0, 1) == 0);
    check(chunks.run(policy, true, 1, 1) == 0);
    check(all.whole == chunks.whole);
    check(all.state == chunks.state);
    check(all.rows == chunks.rows);
}

void fallback() {
    Case full, reduced;
    check(full.run(3) == 0);
    check(reduced.run(1) == 0);
    check(full.stats[2] == 1);
    check(full.stats[11] == 1);
    check(full.stats[6] == 1);
    check(full.stats[width+2] == 0);
    check(full.rows == reduced.rows);
    check(full.whole == reduced.whole);
}

void slow_contact() {
    Case trial, reference;
    trial.params[0] = 1.;
    trial.params[1] = 0.;
    trial.params[14] = 1e9;
    trial.whole[39] = trial.half[39] = 1.;
    trial.whole[49] = trial.half[49] = 1e10;
    reference = trial;
    check(trial.run(0, true, 0, 1) == 0);
    check(trial.stats[1] > 0);
    check(trial.stats[2] == 1);
    check(trial.stats[12]+trial.stats[13]+trial.stats[14] == 1);
    check(reference.run(2, true, 0, 1) == 0);
    check(trial.rows == reference.rows);
    check(trial.whole == reference.whole);
}

void boundary() {
    Case crossing;
    crossing.inputs[1] = 1.1;
    crossing.inputs[5] = -1.1;
    check(crossing.run(1) == -2);
    check(crossing.stats[width+7] == 1);

    Case tangent;
    tangent.state[2] = 1.;
    tangent.inputs = {0, -1.1, 1, 0, 0, -1.2, 1, 0};
    check(tangent.run(1) == 0);
    check(tangent.stats[6] == 0);
}

void invalid() {
    Case malformed;
    malformed.half[34] = 3;
    check(malformed.run(0) == 1);
    Case truncated;
    truncated.whole.pop_back();
    check(truncated.run(1) == 1);
    Case stale;
    stale.half[2] = stale.whole[2];
    check(stale.run(0) == 1);
}

void equilibrium() {
    Case steady;
    steady.inputs = {0, 1.1, 0, 0, 0, 1.1, 0, 0};
    const auto initial = steady.whole;
    check(steady.run(0) == 0);
    check(initial == steady.whole);
    check(std::abs(steady.rows[3]-10.) < 1e-14);
    check(steady.rows[7] == 0.);
}

}  // namespace

int main() {
    pick_contact();
    zero_sine();
    for (int i = 1; i <= 32; ++i) projection(i);
    entry();
    split(0);
    split(1);
    split(3);
    fallback();
    slow_contact();
    boundary();
    invalid();
    equilibrium();
}
