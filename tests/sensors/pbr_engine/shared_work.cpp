// Test-only bridge to the CPU reference. No production ABI changes.
#define PBR_ABI extern "C"
#include "shared_work.hpp"

extern "C" __declspec(dllexport)
int measure_shared(int count, int modes, int samples, double rate,
                   const double *rows, const double *radiation,
                   const double *initial, const double *forces,
                   double *outputs, double *final_state) try {
    using namespace pbr::forced_detail;
    ForcedBank bank;
    bank.n_modes = modes;
    bank.n_samples = samples;
    bank.sample_rate = rate;
    bank.modes = rows;
    bank.radiation = radiation;
    bank.initial_q = initial;
    bank.initial_v = initial + modes;
    bank.final_q = final_state;
    bank.final_v = final_state + modes;
    bank.energy = outputs;
    bank.work = outputs + samples;
    bank.radiated = outputs + 2 * samples;
    bank.nonradiative = outputs + 3 * samples;
    bank.residual = outputs + 4 * samples;
    Sources sources;
    for (int s = 0; s < count; ++s) {
        sources.push_back({forces + s * modes * samples,
                           outputs + (5 + s) * samples});
    }
    return shared_work(bank, sources);
} catch (...) {
    return -99;
}
