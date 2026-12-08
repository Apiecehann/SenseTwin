// SDT-backed voices: liquid streams and bubbles, LuGre friction and the
// retained coupled-impact ABI. Requires the external SDT C sources.
#include "principled_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

extern "C" {
#include "SDT/SDTCommon.h"
#include "SDT/SDTLiquids.h"
#include "SDT/SDTResonators.h"
#include "SDT/SDTInteractors.h"
}

namespace {

using pbr::finite_array;

constexpr double pi = 3.14159265358979323846;

// SDT keeps process-global sample rate & timestep in SDTCommon.c.
// Serialize SDT-backed entry points in-process so concurrent callers never
// race on SDT_setSampleRate.
std::mutex g_sdt_mutex;

struct SDTFluidFlowGuard {
    SDTFluidFlow *p = nullptr;
    ~SDTFluidFlowGuard() { if (p) SDTFluidFlow_free(p); }
};
struct SDTBubbleGuard {
    SDTBubble *p = nullptr;
    ~SDTBubbleGuard() { if (p) SDTBubble_free(p); }
};
struct SDTResonatorGuard {
    SDTResonator *p = nullptr;
    ~SDTResonatorGuard() { if (p) SDTResonator_free(p); }
};
struct SDTFrictionGuard {
    SDTInteractor *p = nullptr;
    ~SDTFrictionGuard() { if (p) SDTFriction_free(p); }
};

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline double uniform01() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
    }
    inline double white() { return 2.0 * uniform01() - 1.0; }
};

struct HydroSVF {
    double ic1eq = 0.0;
    double ic2eq = 0.0;
    inline void process(double x, double cutoff_hz, double q, double sr, double &lp, double &bp) {
        const double hi = 0.42 * sr;
        const double lo = std::min(45.0, hi * 0.5);
        double fc = std::clamp(cutoff_hz, lo, hi);
        double g = std::tan(3.14159265358979323846 * fc / sr);
        double k = 1.0 / std::max(q, 0.35);
        double a1 = 1.0 / (1.0 + g * (g + k));
        double a2 = g * a1;
        double a3 = g * a2;
        double v3 = x - ic2eq;
        double v1 = a1 * ic1eq + a2 * v3;
        double v2 = ic2eq + a2 * ic1eq + a3 * v3;
        ic1eq = 2.0 * v1 - ic1eq;
        ic2eq = 2.0 * v2 - ic2eq;
        lp = v2;
        bp = v1;
    }
};

}  // namespace

PBR_ABI void sdt_bench_seed(uint64_t seed);

PBR_ABI int sdt_pbr_render_fluid_stir(
    const double *power_w,
    const double *aux_power_w,
    const double *flow_mod,
    const double *bubble_rate_hz,
    const double *fill_fraction,
    double min_radius_m,
    double max_radius_m,
    double exp_radius,
    double rise_factor,
    double viscosity_cst,
    double shear_gain,
    double bubble_gain,
    double cup_height_m,
    double cup_radius_m,
    double cup_q,
    double cup_mix,
    const double *drop_times_s,
    const double *drop_radii_m,
    const double *drop_amps,
    int n_drops,
    uint64_t seed,
    double sample_rate,
    double *out_audio,
    int n_samples
) {
    try {
        if (!power_w || !flow_mod || !bubble_rate_hz || !out_audio || n_samples <= 0 || n_drops < 0 ||
            !std::isfinite(sample_rate) || sample_rate < 1000.0 || sample_rate > 1.0e7) {
            return -1;
        }
        if (n_drops > 0 && (!drop_times_s || !drop_radii_m || !drop_amps)) {
            return -1;
        }
        if (!std::isfinite(min_radius_m) || !std::isfinite(max_radius_m) || !std::isfinite(exp_radius) ||
            !std::isfinite(rise_factor) || !std::isfinite(viscosity_cst) || !std::isfinite(shear_gain) ||
            !std::isfinite(bubble_gain) || !std::isfinite(cup_height_m) || !std::isfinite(cup_radius_m) ||
            !std::isfinite(cup_q) || !std::isfinite(cup_mix)) {
            return -1;
        }
        const size_t ns = static_cast<size_t>(n_samples);
        if (!finite_array(power_w, ns) || !finite_array(flow_mod, ns) || !finite_array(bubble_rate_hz, ns) ||
            (aux_power_w && !finite_array(aux_power_w, ns)) ||
            (fill_fraction && !finite_array(fill_fraction, ns))) {
            return -1;
        }
        std::vector<int64_t> drop_sample_idx(static_cast<size_t>(n_drops), -1);
        for (int k = 0; k < n_drops; ++k) {
            if (!std::isfinite(drop_times_s[k]) || !std::isfinite(drop_radii_m[k]) || !std::isfinite(drop_amps[k])) {
                return -1;
            }
            const double pos = drop_times_s[k] * sample_rate;
            if (drop_times_s[k] < 0.0) {
                // Sentinel -1: pre-clip droplet is skipped immediately so it never blocks valid later droplets.
                drop_sample_idx[static_cast<size_t>(k)] = -1;
            } else if (std::isfinite(pos) && pos < static_cast<double>(n_samples)) {
                drop_sample_idx[static_cast<size_t>(k)] = static_cast<int64_t>(pos);
            } else {
                drop_sample_idx[static_cast<size_t>(k)] = static_cast<int64_t>(n_samples) + 1;
            }
        }

        std::lock_guard<std::mutex> lock(g_sdt_mutex);
        SDT_setSampleRate(sample_rate);
        sdt_bench_seed(seed ^ 0x517CC1B727220A95ULL);
        XorShift64 rng(seed ^ 0xA5A5F0F012345678ULL);

        SDTFluidFlowGuard flow_mid{SDTFluidFlow_new(128)};
        SDTFluidFlowGuard flow_fine{SDTFluidFlow_new(160)};
        constexpr int N_BUB_VOICES = 6;
        SDTBubbleGuard drop_bubs[N_BUB_VOICES];
        if (!flow_mid.p || !flow_fine.p) {
            return -2;
        }
        for (int v = 0; v < N_BUB_VOICES; ++v) {
            drop_bubs[v].p = SDTBubble_new();
            if (!drop_bubs[v].p) return -2;
        }

        // Set MaxRadius BEFORE MinRadius because SDT clips MinRadius against current MaxRadius (default 0.015 m).
        auto configure = [](SDTFluidFlow *flow, double lo, double hi, double exponent,
                            double depth, double rise, double threshold) {
            SDTFluidFlow_setMaxRadius(flow, hi);
            SDTFluidFlow_setMinRadius(flow, lo);
            SDTFluidFlow_setExpRadius(flow, exponent);
            SDTFluidFlow_setMinDepth(flow, depth);
            SDTFluidFlow_setMaxDepth(flow, 0.96);
            SDTFluidFlow_setExpDepth(flow, 1.0);
            SDTFluidFlow_setRiseFactor(flow, rise);
            SDTFluidFlow_setRiseCutoff(flow, threshold);
            SDTFluidFlow_setAvgRate(flow, 0.0);
        };
        const double lo = std::clamp(min_radius_m, 0.00055, 0.025);
        const double hi = std::clamp(max_radius_m, lo + 0.0003, 0.035);
        configure(flow_mid.p, lo, hi,
                  std::clamp(exp_radius, 0.6, 5.0), 0.18, std::clamp(rise_factor, 0.02, 0.34), 0.35);
        configure(flow_fine.p, 0.00038, 0.00145, 2.6, 0.25, std::clamp(rise_factor * 1.25, 0.04, 0.32), 0.30);

        double drop_voice_amp[N_BUB_VOICES] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int next_drop = 0;
        int voice_rr = 0;

        HydroSVF bubble_lp, bubble_hp;
        HydroSVF svf_slosh1;
        HydroSVF svf_slosh2;
        HydroSVF svf_spray_hp;
        HydroSVF svf_spray_lp;
        HydroSVF svf_aux_slosh;
        HydroSVF svf_hp;
        HydroSVF svf_cup_f1;
        HydroSVF svf_cup_f3;

        const double visc_scale = std::clamp(std::pow(std::max(viscosity_cst, 0.8), -0.22), 0.38, 1.10);
        const double spray_visc_scale = std::pow(std::max(viscosity_cst, 0.8), -1.15);
        const double hp_cut_hz = 165.0 * std::clamp(visc_scale * 1.45, 0.55, 1.0);
        double env_open = 0.0;
        double env_aux = 0.0;
        const double alpha_atk = 1.0 - std::exp(-1.0 / (0.010 * sample_rate));
        const double alpha_rel = 1.0 - std::exp(-1.0 / (0.042 * sample_rate));
        const double alpha_aux_atk = 1.0 - std::exp(-1.0 / (0.018 * sample_rate));
        const double alpha_aux_rel = 1.0 - std::exp(-1.0 / (0.060 * sample_rate));

        const double h_cup_nom = std::clamp(cup_height_m, 0.040, 0.280);
        const double r_cup_nom = std::clamp(cup_radius_m, 0.015, 0.160);
        const double q_cup_eff = std::clamp(cup_q, 2.2, 6.8);
        const double mix_cup_eff = std::clamp(cup_mix, 0.0, 0.78);

        for (int i = 0; i < n_samples; ++i) {
            const double pw = std::max(power_w[i], 0.0);
            const double t_open = (pw > 1.0e-9) ? std::sqrt(pw / (pw + 0.045)) : 0.0;
            env_open += ((t_open > env_open) ? alpha_atk : alpha_rel) * (t_open - env_open);
            if (pw <= 0.0 && env_open < 1.0e-7) {
                env_open = 0.0;
            }

            const double apw = aux_power_w ? std::max(aux_power_w[i], 0.0) : 0.0;
            const double t_aux = (apw > 1.0e-9) ? std::sqrt(apw / (apw + 0.045)) : 0.0;
            env_aux += ((t_aux > env_aux) ? alpha_aux_atk : alpha_aux_rel) * (t_aux - env_aux);
            if (apw <= 0.0 && env_aux < 1.0e-7) {
                env_aux = 0.0;
            }

            if ((i & 31) == 0) {
                SDTFluidFlow_setAvgRate(flow_mid.p, std::clamp(bubble_rate_hz[i], 0.0, 420.0));
                SDTFluidFlow_setAvgRate(flow_fine.p, std::clamp(bubble_rate_hz[i] * 5.2 * spray_visc_scale, 0.0, 1800.0));
            }

            const double mid = SDTFluidFlow_dsp(flow_mid.p);
            const double fine = SDTFluidFlow_dsp(flow_fine.p);
            const double bub_raw = (mid + 0.34 * fine) * bubble_gain;
            double warm, bp, low, midband;
            bubble_lp.process(bub_raw, 5800.0 * visc_scale, 0.72, sample_rate, warm, bp);
            bubble_hp.process(warm, 140.0, 0.707, sample_rate, low, midband);
            const double bub_sig = warm - low - midband / 0.707;

            while (next_drop < n_drops && drop_sample_idx[static_cast<size_t>(next_drop)] < 0) {
                next_drop++;
            }
            while (next_drop < n_drops && static_cast<int64_t>(i) >= drop_sample_idx[static_cast<size_t>(next_drop)]) {
                if (drop_sample_idx[static_cast<size_t>(next_drop)] < 0) {
                    next_drop++;
                    continue;
                }
                double dr = std::clamp(drop_radii_m[next_drop], 0.0008, 0.0100);
                int v = voice_rr % N_BUB_VOICES;
                voice_rr++;
                drop_voice_amp[v] = drop_amps[next_drop];
                SDTBubble_setRadius(drop_bubs[v].p, dr);
                SDTBubble_setDepth(drop_bubs[v].p, 0.80);
                SDTBubble_setRiseFactor(drop_bubs[v].p, std::clamp(rise_factor * 1.10, 0.015, 0.28));
                SDTBubble_trigger(drop_bubs[v].p);
                SDTBubble_normAmp(drop_bubs[v].p);
                next_drop++;
            }
            double drop_sig = 0.0;
            for (int v = 0; v < N_BUB_VOICES; ++v) {
                drop_sig += SDTBubble_dsp(drop_bubs[v].p) * drop_voice_amp[v];
            }

            double wn = (env_open > 1.0e-7 || env_aux > 1.0e-7) ? rng.white() : 0.0;
            double shear_sig = 0.0;
            if (env_open > 1.0e-7) {
                double mod = std::clamp(flow_mod[i], 0.0, 2.2);
                double fc1 = (180.0 + 310.0 * env_open * (0.6 + 0.4 * mod)) * visc_scale;
                double fc2 = (460.0 + 680.0 * env_open * (0.55 + 0.45 * mod)) * visc_scale;
                double lp1, bp1, lp2, bp2;
                svf_slosh1.process(wn, fc1, 1.75, sample_rate, lp1, bp1);
                svf_slosh2.process(wn, fc2, 1.85, sample_rate, lp2, bp2);

                // Subordinate fine aerated jet-impingement spray (1.5..7.8 kHz, ~ -15 dB below primary stream)
                double lp_sp_lo, bp_sp_lo, lp_sp_hi, bp_sp_hi;
                svf_spray_hp.process(wn, 1550.0, 0.707, sample_rate, lp_sp_lo, bp_sp_lo);
                double sp_hi = wn - lp_sp_lo;
                svf_spray_lp.process(sp_hi, 7800.0 * visc_scale, 0.75, sample_rate, lp_sp_hi, bp_sp_hi);
                double spray = lp_sp_hi * 0.022 * spray_visc_scale * std::clamp(0.4 + 0.6 * mod, 0.0, 1.6);

                double raw_sh = 0.62 * bp1 + 0.44 * bp2 + spray;
                double lp_hp, bp_hp;
                svf_hp.process(raw_sh, hp_cut_hz, 0.707, sample_rate, lp_hp, bp_hp);
                double hp_sh = raw_sh - lp_hp;
                shear_sig = hp_sh * env_open * (0.38 + 0.62 * mod) * shear_gain;
            }

            // Enclosed source-cup swirl/slosh (muffled through cup wall, zero open-air spray)
            double aux_sig = 0.0;
            if (env_aux > 1.0e-7) {
                double fc_a = (225.0 + 340.0 * env_aux) * visc_scale;
                double lpa, bpa;
                svf_aux_slosh.process(wn, fc_a, 1.50, sample_rate, lpa, bpa);
                aux_sig = bpa * env_aux * (shear_gain * 0.92);
            }

            // Quarter-wave open-vessel air-column resonance excited directly by active impingement + bubbles
            double cav_sig = 0.0;
            if (mix_cup_eff > 1.0e-4) {
                double f_frac = fill_fraction ? std::clamp(fill_fraction[i], 0.0, 0.90) : 0.0;
                double h_air = std::max(h_cup_nom * (1.0 - f_frac), 0.012) + 0.61 * r_cup_nom;
                double f1 = std::clamp(343.0 / (4.0 * h_air), 240.0, 2600.0);
                double f3 = std::clamp(3.0 * f1, 720.0, 6200.0);
                double exc_cav = 0.80 * bub_sig + 0.75 * shear_sig;
                double lpc1, bpc1, lpc3, bpc3;
                svf_cup_f1.process(exc_cav, f1, q_cup_eff, sample_rate, lpc1, bpc1);
                svf_cup_f3.process(exc_cav, f3, q_cup_eff * 0.85, sample_rate, lpc3, bpc3);
                cav_sig = mix_cup_eff * (0.95 * bpc1 + 0.24 * bpc3);
            }

            const double sample_val = shear_sig + aux_sig + bub_sig + cav_sig + drop_sig;
            out_audio[i] = std::isfinite(sample_val) ? sample_val : 0.0;
        }

        return finite_array(out_audio, ns) ? 0 : -4;
    } catch (...) {
        return -99;
    }
}

PBR_ABI int sdt_pbr_render_lugre_friction(
    const double *freq_hz,
    const double *rt60_s,
    const double *modal_mass_kg,
    const double *gains,
    int n_modes,
    double k_static,
    double k_dynamic,
    double stribeck_vel,
    double break_away,
    double bristle_stiffness,
    double bristle_dissipation,
    double viscosity,
    double noisiness,
    uint64_t seed,
    double sample_rate,
    const double *slip_vel_m_s,
    const double *normal_force_n,
    double *out_audio,
    int n_samples
) {
    try {
        if (!freq_hz || !rt60_s || !modal_mass_kg || !gains || !slip_vel_m_s || !normal_force_n || !out_audio) {
            return -1;
        }
        if (n_modes < 1 || n_modes > 128 || n_samples < 1 ||
            !std::isfinite(sample_rate) || sample_rate < 1000.0 || sample_rate > 1.0e7) {
            return -1;
        }
        if (!std::isfinite(k_static) || k_static < 0.0 || !std::isfinite(k_dynamic) || k_dynamic < 0.0 ||
            !std::isfinite(stribeck_vel) || !std::isfinite(break_away) ||
            !std::isfinite(bristle_stiffness) || !std::isfinite(bristle_dissipation) ||
            !std::isfinite(viscosity) || !std::isfinite(noisiness)) {
            return -1;
        }
        const size_t nm = static_cast<size_t>(n_modes);
        const size_t ns = static_cast<size_t>(n_samples);
        if (!finite_array(freq_hz, nm) || !finite_array(rt60_s, nm) ||
            !finite_array(modal_mass_kg, nm) || !finite_array(gains, nm) ||
            !finite_array(slip_vel_m_s, ns) || !finite_array(normal_force_n, ns)) {
            return -1;
        }
        for (int k = 0; k < n_modes; ++k) {
            if (!(freq_hz[k] > 0.0 && rt60_s[k] > 0.0 && modal_mass_kg[k] > 0.0)) return -1;
        }
        // Preserve exact frictionless silence when both Coulomb coefficients are zero.
        if (k_static == 0.0 && k_dynamic == 0.0) {
            std::fill_n(out_audio, ns, 0.0);
            return 0;
        }

        std::lock_guard<std::mutex> lock(g_sdt_mutex);
        SDT_setSampleRate(sample_rate);
        sdt_bench_seed(seed ^ 0x3C6EF372FE94F82BULL);

        SDTResonatorGuard guide_guard{SDTResonator_new(1, 1)};
        SDTResonatorGuard body_guard{SDTResonator_new(n_modes, 1)};
        SDTFrictionGuard fric_guard{SDTFriction_new()};
        if (!guide_guard.p || !body_guard.p || !fric_guard.p) {
            return -2;
        }
        SDTResonator *guide = guide_guard.p;
        SDTResonator *body = body_guard.p;
        SDTInteractor *fric = fric_guard.p;

        SDTResonator_setFrequency(guide, 0, 0.0);
        SDTResonator_setDecay(guide, 0, 0.0);
        SDTResonator_setWeight(guide, 0, 1.0);
        SDTResonator_setGain(guide, 0, 0, 1.0);
        SDTResonator_setFragmentSize(guide, 1.0);
        SDTResonator_setActiveModes(guide, 1);

        const double ln1000 = std::log(1000.0);
        for (int k = 0; k < n_modes; ++k) {
            SDTResonator_setFrequency(body, k, std::clamp(freq_hz[k], 30.0, 0.44 * sample_rate));
            SDTResonator_setDecay(body, k, 2.0 * std::max(rt60_s[k], 2.0e-4) / ln1000);
            SDTResonator_setWeight(body, k, std::max(modal_mass_kg[k], 5.0e-4));
            SDTResonator_setGain(body, 0, k, std::max(gains[k], 1.0e-9));
        }
        SDTResonator_setFragmentSize(body, 1.0);
        SDTResonator_setActiveModes(body, n_modes);

        const double ks_eff = std::clamp(k_static, 0.0, 1.2);
        const double kd_eff = std::clamp(k_dynamic, 0.0, ks_eff);
        SDTInteractor_setFirstResonator(fric, guide);
        SDTInteractor_setSecondResonator(fric, body);
        SDTInteractor_setFirstPoint(fric, 0);
        SDTInteractor_setSecondPoint(fric, 0);
        SDTFriction_setStaticCoefficient(fric, ks_eff);
        SDTFriction_setDynamicCoefficient(fric, kd_eff);
        SDTFriction_setStribeckVelocity(fric, std::max(stribeck_vel, 0.003));
        SDTFriction_setBreakAway(fric, std::clamp(break_away, 0.02, 0.95));
        SDTFriction_setStiffness(fric, std::clamp(bristle_stiffness, 20.0, 2.5e5));
        SDTFriction_setDissipation(fric, std::clamp(bristle_dissipation, 0.2, 5.0e3));
        SDTFriction_setViscosity(fric, std::max(viscosity, 0.0));
        SDTFriction_setNoisiness(fric, std::clamp(noisiness, 0.0, 1.0));

        HydroSVF svf_rad_hp;
        double f_quasi_static = 0.0;
        const double alpha_dc = 1.0 - std::exp(-1.0 / (0.004 * sample_rate));

        for (int i = 0; i < n_samples; ++i) {
            const double fn = std::max(normal_force_n[i], 0.0);
            const double vs = slip_vel_m_s[i];
            if (fn <= 1.0e-7) {
                // True separation: execute SDTInteractor_computeForce at fn = 0 so SDT resets bristle displacement z.
                f_quasi_static *= 0.98;
                SDTResonator_setVelocity(guide, 0, 0.0);
                SDTFriction_setNormalForce(fric, 0.0);
                (void)SDTInteractor_computeForce(fric);
                SDTResonator_applyForce(body, 0, 0.0);
            } else {
                // Contact loaded (including stationary guide with vs == 0 while body rings): retain relative dynamics.
                SDTResonator_setVelocity(guide, 0, vs);
                SDTFriction_setNormalForce(fric, fn);
                double f = SDTInteractor_computeForce(fric);
                if (!std::isfinite(f)) f = 0.0;
                const double f_cap = 2.5 * std::max(ks_eff, kd_eff) * fn + 0.5;
                f = std::clamp(f, -f_cap, f_cap);
                f_quasi_static += alpha_dc * (f - f_quasi_static);
                const double f_dyn = f - f_quasi_static;
                SDTResonator_applyForce(body, 0, -f_dyn);
            }
            SDTResonator_dsp(body);
            double vel = SDTResonator_getVelocity(body, 0);
            vel = std::isfinite(vel) ? vel : 0.0;
            double lp_r, bp_r;
            svf_rad_hp.process(vel, 185.0, 0.707, sample_rate, lp_r, bp_r);
            out_audio[i] = vel - lp_r;
        }

        return finite_array(out_audio, ns) ? 0 : -4;
    } catch (...) {
        return -99;
    }
}

// 3. sdt_pbr_render_coupled_impacts (retained legacy ABI):
//    8x-oversampled passive Hunt-Crossley nonlinear viscoelastic impact with independent adaptive-substepped
//    contact states driving persistent dual multi-mode SDTResonators (`resA` + `resB`).
PBR_ABI int sdt_pbr_render_coupled_impacts(
    const double *f_a,
    const double *rt_a,
    const double *m_a,
    const double *g_a,
    int n_modes_a,
    const double *f_b,
    const double *rt_b,
    const double *m_b,
    const double *g_b_center,
    const double *g_b_edge,
    const double *g_b_rad,
    int n_modes_b,
    const double *ev_times_s,
    const double *ev_vel_m_s,
    const double *ev_mass_eff_kg,
    const double *ev_stiffness,
    const double *ev_dissipation,
    const double *ev_shape,
    const double *ev_edge_mix,
    int n_events,
    const double *seating_damp_env,
    double hp_cutoff_hz,
    double lp_cutoff_hz,
    double mix_a,
    double mix_b,
    double force_transient_mix,
    double sample_rate,
    double *out_audio,
    double *out_force,
    int n_samples
) {
    try {
        if (!out_audio || n_samples <= 0 || n_events < 0 || n_modes_a < 0 || n_modes_b < 0 ||
            !std::isfinite(sample_rate) || sample_rate < 4000.0 || sample_rate > 1.0e7) {
            return -1;
        }
        if (!std::isfinite(hp_cutoff_hz) || !std::isfinite(lp_cutoff_hz) ||
            !std::isfinite(mix_a) || !std::isfinite(mix_b) || !std::isfinite(force_transient_mix)) {
            return -1;
        }
        const size_t ns = static_cast<size_t>(n_samples);
        if (n_events == 0) {
            std::fill_n(out_audio, ns, 0.0);
            if (out_force) std::fill_n(out_force, ns, 0.0);
            return 0;
        }
        if (!ev_times_s || !ev_vel_m_s || !ev_mass_eff_kg || !ev_stiffness || !ev_dissipation || !ev_shape) {
            return -1;
        }
        if ((n_modes_a > 0 && (!f_a || !rt_a || !m_a || !g_a)) ||
            (n_modes_b > 0 && (!f_b || !rt_b || !m_b || !g_b_center))) {
            return -1;
        }
        const size_t ne = static_cast<size_t>(n_events);
        const size_t nma = static_cast<size_t>(n_modes_a);
        const size_t nmb = static_cast<size_t>(n_modes_b);
        if (!finite_array(ev_times_s, ne) || !finite_array(ev_vel_m_s, ne) ||
            !finite_array(ev_mass_eff_kg, ne) || !finite_array(ev_stiffness, ne) ||
            !finite_array(ev_dissipation, ne) || !finite_array(ev_shape, ne) ||
            (ev_edge_mix && !finite_array(ev_edge_mix, ne)) ||
            (seating_damp_env && !finite_array(seating_damp_env, ns)) ||
            (n_modes_a > 0 && (!finite_array(f_a, nma) || !finite_array(rt_a, nma) ||
                               !finite_array(m_a, nma) || !finite_array(g_a, nma))) ||
            (n_modes_b > 0 && (!finite_array(f_b, nmb) || !finite_array(rt_b, nmb) ||
                               !finite_array(m_b, nmb) || !finite_array(g_b_center, nmb) ||
                               (g_b_edge && !finite_array(g_b_edge, nmb)) ||
                               (g_b_rad && !finite_array(g_b_rad, nmb))))) {
            return -1;
        }

        std::lock_guard<std::mutex> lock(g_sdt_mutex);
        constexpr int oversample = 8;
        const double sr_int = sample_rate * static_cast<double>(oversample);
        const double dt_int = 1.0 / sr_int;
        SDT_setSampleRate(sr_int);
        const double ln1000 = std::log(1000.0);

        struct ActiveContact {
            double m_eff;
            double k_h;
            double diss;
            double shape;
            double edge_mix;
            double u_pen;
            double v_pen;
            int substeps;
        };

        // Pre-allocate vector before creating SDT resonators and use RAII guards so no exception leaks.
        std::vector<int64_t> ev_sub_idx(ne);
        for (size_t e = 0; e < ne; ++e) {
            const double pos = ev_times_s[e] * sr_int;
            if (ev_times_s[e] < 0.0 || !std::isfinite(pos) || pos >= static_cast<double>(ns) * oversample) {
                ev_sub_idx[e] = -1;
            } else {
                ev_sub_idx[e] = static_cast<int64_t>(std::llround(pos));
            }
        }
        std::vector<ActiveContact> active;

        SDTResonatorGuard res_a_guard{n_modes_a > 0 ? SDTResonator_new(n_modes_a, 1) : nullptr};
        if (n_modes_a > 0 && !res_a_guard.p) return -2;
        SDTResonatorGuard res_b_guard{n_modes_b > 0 ? SDTResonator_new(n_modes_b, 3) : nullptr};
        if (n_modes_b > 0 && !res_b_guard.p) return -2;
        SDTResonator *res_a = res_a_guard.p;
        SDTResonator *res_b = res_b_guard.p;
        if (res_a) {
            for (int k = 0; k < n_modes_a; ++k) {
                SDTResonator_setFrequency(res_a, k, std::clamp(f_a[k], 35.0, 0.44 * sample_rate));
                SDTResonator_setDecay(res_a, k, 2.0 * std::max(rt_a[k], 3.0e-4) / ln1000);
                SDTResonator_setWeight(res_a, k, std::max(m_a[k], 2.0e-4));
                SDTResonator_setGain(res_a, 0, k, std::max(g_a[k], 1.0e-9));
            }
            SDTResonator_setFragmentSize(res_a, 1.0);
            SDTResonator_setActiveModes(res_a, n_modes_a);
        }
        // res_b has 3 pickups: 0 = center excitation, 1 = edge excitation, 2 = acoustic radiation listener
        if (res_b) {
            for (int k = 0; k < n_modes_b; ++k) {
                SDTResonator_setFrequency(res_b, k, std::clamp(f_b[k], 35.0, 0.44 * sample_rate));
                SDTResonator_setDecay(res_b, k, 2.0 * std::max(rt_b[k], 3.0e-4) / ln1000);
                SDTResonator_setWeight(res_b, k, std::max(m_b[k], 2.0e-4));
                double gc = std::max(g_b_center[k], 1.0e-9);
                double ge = g_b_edge ? std::max(g_b_edge[k], 1.0e-9) : gc;
                double gr = g_b_rad ? std::max(g_b_rad[k], 1.0e-9) : gc;
                SDTResonator_setGain(res_b, 0, k, gc);
                SDTResonator_setGain(res_b, 1, k, ge);
                SDTResonator_setGain(res_b, 2, k, gr);
            }
            SDTResonator_setFragmentSize(res_b, 1.0);
            SDTResonator_setActiveModes(res_b, n_modes_b);
        }

        HydroSVF svf_hp;
        HydroSVF svf_lp;
        size_t next_ev = 0;
        double last_damp_mult = 1.0;
        double prev_f = 0.0;

        for (int i = 0; i < n_samples; ++i) {
            if (seating_damp_env && ((i & 31) == 0)) {
                double d_mult = std::clamp(1.0 / (1.0 + std::max(seating_damp_env[i], 0.0)), 0.06, 1.0);
                if (std::abs(d_mult - last_damp_mult) > 0.02) {
                    last_damp_mult = d_mult;
                    if (res_a) {
                        for (int k = 0; k < n_modes_a; ++k) {
                            SDTResonator_setDecay(res_a, k, 2.0 * std::max(rt_a[k] * d_mult, 3.0e-4) / ln1000);
                        }
                    }
                    if (res_b) {
                        for (int k = 0; k < n_modes_b; ++k) {
                            SDTResonator_setDecay(res_b, k, 2.0 * std::max(rt_b[k] * (0.45 + 0.55 * d_mult), 3.0e-4) / ln1000);
                        }
                    }
                }
            }

            double acc_vel = 0.0;
            double acc_force = 0.0;
            for (int sub = 0; sub < oversample; ++sub) {
                const int64_t k_sub = static_cast<int64_t>(i) * oversample + sub;
                while (next_ev < ne && (ev_sub_idx[next_ev] < 0 || k_sub >= ev_sub_idx[next_ev])) {
                    const size_t e = next_ev++;
                    if (ev_sub_idx[e] < 0 || ev_vel_m_s[e] <= 0.0) continue;
                    const double m_eff = std::clamp(ev_mass_eff_kg[e], 5.0e-4, 15.0);
                    const double v_imp = std::clamp(ev_vel_m_s[e], 0.0, 8.0);
                    const double k_h = std::clamp(ev_stiffness[e], 1.0e3, 2.0e11);
                    const double diss = std::clamp(ev_dissipation[e], 0.0, 80.0);
                    const double shape = std::clamp(ev_shape[e], 1.10, 2.50);
                    const double edge_mix = ev_edge_mix ? std::clamp(ev_edge_mix[e], 0.0, 1.0) : 0.0;
                    // Estimate contact duration and elastic-viscous stiffness to choose stable passive substep count.
                    const double u_max = std::pow((shape + 1.0) * 0.5 * m_eff * v_imp * v_imp / k_h, 1.0 / (shape + 1.0));
                    const double tau_est = (u_max > 0.0) ? (2.5 * u_max / std::max(v_imp, 1.0e-6)) : dt_int;
                    const double k_tan = k_h * shape * std::pow(std::max(u_max, 1.0e-12), shape - 1.0);
                    const double omega_est = std::sqrt(k_tan / m_eff) * (1.0 + diss * v_imp);
                    const double req_tau = std::ceil(32.0 * dt_int / std::max(tau_est, 1.0e-12));
                    const double req_om = std::ceil(12.0 * dt_int * omega_est);
                    const int sub_n = std::clamp(
                        static_cast<int>(std::max({1.0, std::isfinite(req_tau) ? req_tau : 1.0,
                                                   std::isfinite(req_om) ? req_om : 1.0})),
                        1, 2048
                    );
                    active.push_back(ActiveContact{m_eff, k_h, diss, shape, edge_mix, 0.0, v_imp, sub_n});
                }

                double f_tot = 0.0;
                double f_center = 0.0;
                double f_edge = 0.0;
                size_t write_idx = 0;
                for (size_t c_idx = 0; c_idx < active.size(); ++c_idx) {
                    ActiveContact &ac = active[c_idx];
                    const double h_sub = dt_int / static_cast<double>(ac.substeps);
                    double f_sum = 0.0;
                    bool alive = true;
                    for (int s_step = 0; s_step < ac.substeps; ++s_step) {
                        ac.u_pen += ac.v_pen * h_sub;
                        if (ac.u_pen <= 0.0) {
                            if (ac.v_pen <= 0.0) {
                                alive = false;
                                break;
                            }
                            continue;
                        }
                        const double damp_term = std::max(0.0, 1.0 + ac.diss * ac.v_pen);
                        double f_s = ac.k_h * std::pow(ac.u_pen, ac.shape) * damp_term;
                        if (!std::isfinite(f_s)) {
                            alive = false;
                            break;
                        }
                        // Energy-passive velocity update guard (never accelerate past initial kinetic energy).
                        const double dv = (f_s / ac.m_eff) * h_sub;
                        ac.v_pen -= dv;
                        f_sum += f_s;
                    }
                    const double f_avg = f_sum / static_cast<double>(ac.substeps);
                    f_tot += f_avg;
                    f_center += f_avg * (1.0 - ac.edge_mix);
                    f_edge += f_avg * ac.edge_mix;
                    if (alive) {
                        if (write_idx != c_idx) active[write_idx] = ac;
                        ++write_idx;
                    }
                }
                active.resize(write_idx);

                double va = 0.0;
                if (res_a) {
                    if (f_tot > 0.0) SDTResonator_applyForce(res_a, 0, f_tot);
                    SDTResonator_dsp(res_a);
                    va = SDTResonator_getVelocity(res_a, 0);
                    if (!std::isfinite(va)) va = 0.0;
                }
                double vb = 0.0;
                if (res_b) {
                    if (f_center > 1.0e-12) SDTResonator_applyForce(res_b, 0, -f_center);
                    if (f_edge > 1.0e-12) SDTResonator_applyForce(res_b, 1, -f_edge);
                    SDTResonator_dsp(res_b);
                    vb = SDTResonator_getVelocity(res_b, 2);
                    if (!std::isfinite(vb)) vb = 0.0;
                }

                const double df = (f_tot - prev_f) * (1.0 / 12000.0);
                prev_f = f_tot;
                acc_vel += (mix_a * va + mix_b * vb + force_transient_mix * df);
                acc_force += f_tot;
            }

            const double raw_y = acc_vel / static_cast<double>(oversample);
            double lp_h, bp_h, lp_l, bp_l;
            svf_hp.process(raw_y, std::clamp(hp_cutoff_hz, 45.0, 1200.0), 0.707, sample_rate, lp_h, bp_h);
            const double y_hp = raw_y - lp_h;
            svf_lp.process(y_hp, std::clamp(lp_cutoff_hz, 1200.0, 0.44 * sample_rate), 0.707, sample_rate, lp_l, bp_l);
            out_audio[i] = lp_l;
            if (out_force) {
                out_force[i] = acc_force / static_cast<double>(oversample);
            }
        }

        return finite_array(out_audio, ns) ? 0 : -4;
    } catch (...) {
        return -99;
    }
}

