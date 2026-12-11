// Deterministic SDT resonator stub with test-only DSP tracing.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <new>
#include <vector>

#include "SDT/SDTCommon.h"
#include "SDT/SDTResonators.h"
#include "SDT/SDTStub.h"

extern "C" {

struct SDTResonator {
    int id;
    int n_modes;
    int dsp_count;
    std::vector<double> velocity;
    std::vector<double> pending_force;
    std::vector<double> decay;
    std::vector<double> weight;
};

namespace {

int g_next_id = 0;
struct TraceFrame {
    int id;
    double velocity;
    double force;
};
std::vector<TraceFrame> g_trace;

TraceFrame last_frame(int id, bool *found) {
    for (auto it = g_trace.rbegin(); it != g_trace.rend(); ++it) {
        if (it->id == id) {
            *found = true;
            return *it;
        }
    }
    *found = false;
    return {};
}

bool has_mode(SDTResonator *resonator, int mode) {
    if (resonator == nullptr) return false;
    if (mode < 0) return false;
    return mode < resonator->n_modes;
}

double decay_coefficient(double value) {
    if (value <= 0.0) return 1.0;
    const double rate = SDT_getSampleRate();
    if (rate <= 0.0) return 1.0;
    return std::exp(-1.0 / (value * rate));
}

}  // namespace

SDTResonator *SDTResonator_new(int n_modes, int n_pickups) {
    (void)n_pickups;
    const int count = std::clamp(n_modes, 1, 128);
    auto *resonator = static_cast<SDTResonator *>(
        std::malloc(sizeof(SDTResonator)));
    if (resonator == nullptr) return nullptr;
    new (resonator) SDTResonator();
    resonator->id = g_next_id++;
    resonator->n_modes = count;
    resonator->dsp_count = 0;
    resonator->velocity.assign(count, 0.0);
    resonator->pending_force.assign(count, 0.0);
    resonator->decay.assign(count, 1.0);
    resonator->weight.assign(count, 1.0);
    return resonator;
}

void SDTResonator_free(SDTResonator *resonator) {
    if (resonator == nullptr) return;
    resonator->velocity.clear();
    resonator->pending_force.clear();
    resonator->decay.clear();
    resonator->weight.clear();
    resonator->~SDTResonator();
    std::free(resonator);
}

void SDTResonator_dsp(SDTResonator *resonator) {
    if (resonator == nullptr) return;
    const double applied_force = resonator->pending_force[0];
    for (int mode = 0; mode < resonator->n_modes; ++mode) {
        resonator->velocity[mode] *= resonator->decay[mode];
        resonator->velocity[mode] +=
            resonator->pending_force[mode] / resonator->weight[mode];
        resonator->pending_force[mode] = 0.0;
    }
    resonator->dsp_count += 1;
    g_trace.push_back({resonator->id, resonator->velocity[0],
                       applied_force});
}

void SDTResonator_setFrequency(SDTResonator *resonator, int mode,
                               double value) {
    (void)resonator;
    (void)mode;
    (void)value;
}

void SDTResonator_setDecay(SDTResonator *resonator, int mode, double value) {
    if (!has_mode(resonator, mode)) return;
    resonator->decay[mode] = decay_coefficient(value);
}

void SDTResonator_setWeight(SDTResonator *resonator, int mode, double value) {
    if (!has_mode(resonator, mode)) return;
    resonator->weight[mode] = std::max(value, 1.0e-12);
}

void SDTResonator_setGain(SDTResonator *resonator, int pickup, int mode,
                          double value) {
    (void)resonator;
    (void)pickup;
    (void)mode;
    (void)value;
}

void SDTResonator_setFragmentSize(SDTResonator *resonator, double value) {
    (void)resonator;
    (void)value;
}

void SDTResonator_setActiveModes(SDTResonator *resonator, int value) {
    if (resonator == nullptr) return;
    resonator->n_modes = std::clamp(value, 1, 128);
}

void SDTResonator_setVelocity(SDTResonator *resonator, int index,
                              double value) {
    if (!has_mode(resonator, index)) return;
    resonator->velocity[index] = value;
}

double SDTResonator_getVelocity(SDTResonator *resonator, int index) {
    return has_mode(resonator, index) ? resonator->velocity[index] : 0.0;
}

void SDTResonator_applyForce(SDTResonator *resonator, int index,
                             double value) {
    if (!has_mode(resonator, index)) return;
    resonator->pending_force[index] += value;
}

void SDTStub_ResetTrace(void) {
    g_trace.clear();
    g_next_id = 0;
}

int SDTStub_TraceCount(void) {
    return static_cast<int>(g_trace.size());
}

int SDTStub_TraceAt(int index, int *resonator_id, double *velocity,
                    double *force) {
    if (index < 0 || index >= SDTStub_TraceCount()) return 0;
    const TraceFrame &frame = g_trace[index];
    *resonator_id = frame.id;
    *velocity = frame.velocity;
    *force = frame.force;
    return 1;
}

int SDTStub_LastDspCount(int resonator_id) {
    bool found = false;
    const TraceFrame frame = last_frame(resonator_id, &found);
    return found ? static_cast<int>(std::count_if(
        g_trace.begin(), g_trace.end(), [resonator_id](const TraceFrame &item) {
            return item.id == resonator_id;
        })) : 0;
}

double SDTStub_LastVelocity(int resonator_id) {
    bool found = false;
    const TraceFrame frame = last_frame(resonator_id, &found);
    return found ? frame.velocity : 0.0;
}

double SDTStub_LastForce(int resonator_id) {
    bool found = false;
    const TraceFrame frame = last_frame(resonator_id, &found);
    return found ? frame.force : 0.0;
}

}  // extern "C"
