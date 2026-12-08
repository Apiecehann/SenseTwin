// SDT-free principled impact kernel.
#include "principled_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace pbr {

inline bool finite_array(const double *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

constexpr double pi = 3.14159265358979323846;
constexpr int fir_span = 96;  // base-rate samples; causal linear-phase delay = 48 samples

std::vector<double> decimation_kernel(int os) {
    const int length = fir_span * os + 1;
    std::vector<double> taps(static_cast<size_t>(length));
    double sum = 0.0;
    for (int i = 0; i < length; ++i) {
        const double x = (i - length / 2) / static_cast<double>(os);
        const double phase = 2.0 * pi * i / (length - 1);
        const double window = 0.42 - 0.5 * std::cos(phase) + 0.08 * std::cos(2.0 * phase);
        taps[static_cast<size_t>(i)] = window * (x == 0.0 ? 0.89 : std::sin(0.89 * pi * x) / (pi * x));
        sum += taps[static_cast<size_t>(i)];
    }
    for (double &tap : taps) tap /= sum;
    return taps;
}

bool contact_pulse(const double *event, double sr, const std::vector<double> &fir8,
                   const std::vector<double> &fir16, double *force, double *derivative,
                   int capacity, int &count) {
    const double v0 = event[1], m = event[2], k = event[3], hc = event[4];
    if (!(std::isfinite(v0) && v0 > 0.0 && std::isfinite(m) && m > 0.0 &&
          std::isfinite(k) && k > 0.0 && std::isfinite(hc) && hc >= 0.0 &&
          std::isfinite(event[5]) && event[5] > 0.0)) {
        return false;
    }
    const double tau = 2.87 * std::pow((m * m) / (0.5625 * k * k * v0), 0.2);
    if (!std::isfinite(tau) || tau <= 0.0) return false;
    const int os = tau < 0.00008 ? 16 : 8;
    const auto &fir = os == 16 ? fir16 : fir8;
    const double rate = os * sr;
    // At least 160 integration points per elastic collision even for a light, stiff tip.
    const double needed = std::ceil(160.0 / (rate * tau));
    if (!std::isfinite(needed) || needed > 4096.0) return false;
    const int substeps = std::max(1, static_cast<int>(needed));
    const double dt = 1.0 / (rate * substeps);
    const int phase = std::clamp(
        static_cast<int>(std::llround((event[0] * sr - std::floor(event[0] * sr)) * os)),
        0,
        os
    );
    std::vector<double> fine(static_cast<size_t>(phase), 0.0);
    double x = 0.0, v = v0;
    bool released = false;
    while (!released) {
        if (fine.size() / static_cast<size_t>(os) + static_cast<size_t>(fir_span) + 2 >= static_cast<size_t>(capacity)) {
            return false;
        }
        double sum = 0.0;
        for (int i = 0; i < substeps; ++i) {
            x += dt * v;
            if (x <= 0.0) {
                released = true;
                break;
            }
            const double f = k * x * std::sqrt(x) * std::max(0.0, 1.0 + hc * v);
            v -= dt * f / m;
            if (!std::isfinite(v) || !std::isfinite(f)) return false;
            sum += f;
        }
        fine.push_back(sum / substeps);
    }
    const size_t raw_count = (fine.size() + fir.size() - 1 + static_cast<size_t>(os) - 1) / static_cast<size_t>(os);
    if (raw_count > static_cast<size_t>(capacity) || raw_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    count = static_cast<int>(raw_count);
    // Differentiate at the internal rate, then low-pass both channels before sampling.
    // Include the final step from the last positive force back to zero.
    std::vector<double> df(fine.size() + 1);
    double previous = 0.0;
    for (size_t j = 0; j < df.size(); ++j) {
        const double now = j < fine.size() ? fine[j] : 0.0;
        df[j] = (now - previous) * rate;
        previous = now;
    }
    const int64_t fir_len = static_cast<int64_t>(fir.size());
    const int64_t fine_len = static_cast<int64_t>(fine.size());
    for (int i = 0; i < count; ++i) {
        const int64_t end = static_cast<int64_t>(i) * os;
        const int64_t j_lo = std::max<int64_t>(0, end - fir_len + 1);
        const int64_t j_hi = std::min<int64_t>(end, fine_len);
        double f_acc = 0.0;
        double df_acc = 0.0;
        for (int64_t j = j_lo; j <= j_hi; ++j) {
            const double tap = fir[static_cast<size_t>(end - j)];
            if (j < fine_len) f_acc += tap * fine[static_cast<size_t>(j)];
            df_acc += tap * df[static_cast<size_t>(j)];
        }
        force[i] += f_acc;
        derivative[i] += df_acc;
    }
    return true;
}

// Each mode row contains frequency, RT60, modal mass and real radiated Pa/(m/s).
// Optional `quad` supplies the imaginary (quadrature) radiation gain Pa/(m/s) for complex Rayleigh radiation.

bool render_principled_bank(const double *modes, int nm, const double *quad, const double *pickup,
                            const std::vector<int> &start, const std::vector<int> &length,
                            const double *pulses, int stride, const double *seating,
                            double sr, double *audio, int n) {
    if (nm == 0) return true;
    std::vector<double> drive(static_cast<size_t>(n));
    const size_t stride_sz = static_cast<size_t>(stride);
    const size_t nm_sz = static_cast<size_t>(nm);
    for (int j = 0; j < nm; ++j) {
        const double *mode = modes + static_cast<size_t>(4) * static_cast<size_t>(j);
        const double hz = mode[0], rt = mode[1], mass = mode[2], gain = mode[3];
        const double q_gain = quad ? quad[j] : 0.0;
        if (!(std::isfinite(hz) && hz > 0.0 && hz < 0.5 * sr &&
              std::isfinite(rt) && rt > 0.0 &&
              std::isfinite(mass) && mass > 0.0 &&
              std::isfinite(gain) && gain >= 0.0 &&
              std::isfinite(q_gain))) {
            return false;
        }
        std::fill(drive.begin(), drive.end(), 0.0);
        for (size_t e = 0; e < start.size(); ++e) {
            const double p_ev = pickup[e * nm_sz + static_cast<size_t>(j)];
            if (!std::isfinite(p_ev)) return false;
            const double weight = p_ev / (mass * sr);
            const int s_e = start[e];
            const int len_e = std::min(length[e], n - s_e);
            const double *pulse_row = pulses + e * stride_sz;
            for (int i = 0; i < len_e; ++i) {
                drive[static_cast<size_t>(s_e + i)] += weight * pulse_row[i];
            }
        }
        // Exact pole rotation for the measured damped frequency and RT60.
        const double angle = 2.0 * pi * hz / sr;
        const double gamma = std::log(1000.0) / rt;
        const double radius = std::exp(-gamma / sr);
        const double c = radius * std::cos(angle);
        const double s = radius * std::sin(angle);
        const double damp_ratio = gamma / (2.0 * pi * hz);
        double re = 0.0, im = 0.0;
        if (quad != nullptr) {
            // Exact complex Rayleigh pressure-from-acceleration transfer function matching loaded_contact.py:
            //   p(t) = Re[ j * (G_re + j * G_im) * V(t) ] = G_re * (a(t)/omega) - G_im * v(t),
            // where v(t) = re - q*im and a(t)/omega = -2*q*re - (1 - q^2)*im.
            const double one_m_q2 = 1.0 - damp_ratio * damp_ratio;
            const double two_q = 2.0 * damp_ratio;
            for (int i = 0; i < n; ++i) {
                const double decay = seating ? seating[i] : 1.0;
                const double next = (c * re - s * im) * decay + drive[static_cast<size_t>(i)];
                im = (s * re + c * im) * decay;
                re = next;
                const double vel = re - damp_ratio * im;
                const double acc_w = -two_q * re - one_m_q2 * im;
                audio[i] += gain * acc_w - q_gain * vel;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const double decay = seating ? seating[i] : 1.0;
                const double next = (c * re - s * im) * decay + drive[static_cast<size_t>(i)];
                im = (s * re + c * im) * decay;
                re = next;
                audio[i] += gain * (re - damp_ratio * im);
            }
        }
    }
    return finite_array(audio, static_cast<size_t>(n));
}

int render_principled_impacts_impl(
    const double *modes_a, int n_modes_a, const double *quad_a, const double *ev_pickup_a,
    const double *modes_b, int n_modes_b, const double *quad_b, const double *ev_pickup_b,
    const double *events, int n_events, const double *seating_decay, double sample_rate,
    double *out_audio, double *out_force, double *out_dforce_dt,
    double *event_force, double *event_dforce_dt, int pulse_stride, int n_samples
) {
    if (n_samples <= 0 || n_events < 0 || n_modes_a < 0 || n_modes_b < 0 ||
        !std::isfinite(sample_rate) || !(sample_rate > 0.0) || sample_rate > 1.0e7 ||
        !out_audio || !out_force || !out_dforce_dt) {
        return -1;
    }
    std::fill_n(out_audio, n_samples, 0.0);
    std::fill_n(out_force, n_samples, 0.0);
    std::fill_n(out_dforce_dt, n_samples, 0.0);
    if (!n_events) return 0;
    if (!events || !event_force || !event_dforce_dt || pulse_stride <= fir_span ||
        (n_modes_a > 0 && (!modes_a || !ev_pickup_a)) ||
        (n_modes_b > 0 && (!modes_b || !ev_pickup_b))) {
        return -1;
    }
    const size_t stride_sz = static_cast<size_t>(pulse_stride);
    const size_t ev_sz = static_cast<size_t>(n_events);
    if (ev_sz > std::numeric_limits<size_t>::max() / stride_sz) return -1;
    const size_t cells = ev_sz * stride_sz;
    std::fill_n(event_force, cells, 0.0);
    std::fill_n(event_dforce_dt, cells, 0.0);

    const auto fir8 = decimation_kernel(8);
    const auto fir16 = decimation_kernel(16);
    std::vector<int> start(ev_sz), length(ev_sz);
    for (int e = 0; e < n_events; ++e) {
        const double *ev = events + static_cast<size_t>(6) * static_cast<size_t>(e);
        for (int j = 0; j < 6; ++j) {
            if (!std::isfinite(ev[j])) return -2;
        }
        const double pos_samp = ev[0] * sample_rate;
        if (ev[0] < 0.0 || !std::isfinite(pos_samp) || pos_samp >= static_cast<double>(n_samples)) {
            return -2;
        }
        start[static_cast<size_t>(e)] = static_cast<int>(std::floor(pos_samp));
        double *f = event_force + static_cast<size_t>(e) * stride_sz;
        double *df = event_dforce_dt + static_cast<size_t>(e) * stride_sz;
        if (!contact_pulse(ev, sample_rate, fir8, fir16, f, df, pulse_stride, length[static_cast<size_t>(e)])) {
            return -3;
        }
        const int s_e = start[static_cast<size_t>(e)];
        const int len_e = std::min(length[static_cast<size_t>(e)], n_samples - s_e);
        for (int j = 0; j < len_e; ++j) {
            out_force[s_e + j] += f[j];
            out_dforce_dt[s_e + j] += df[j];
        }
    }
    if (seating_decay) {
        for (int i = 0; i < n_samples; ++i) {
            if (!std::isfinite(seating_decay[i]) || seating_decay[i] < 0.0 || seating_decay[i] > 1.0) {
                return -2;
            }
        }
    }
    if (!render_principled_bank(modes_a, n_modes_a, quad_a, ev_pickup_a, start, length, event_force,
                                pulse_stride, seating_decay, sample_rate, out_audio, n_samples)) {
        return -2;
    }
    if (!render_principled_bank(modes_b, n_modes_b, quad_b, ev_pickup_b, start, length, event_force,
                                pulse_stride, seating_decay, sample_rate, out_audio, n_samples)) {
        return -2;
    }
    if (!finite_array(out_force, static_cast<size_t>(n_samples)) ||
        !finite_array(out_dforce_dt, static_cast<size_t>(n_samples))) {
        return -2;
    }
    return 0;
}

}  // namespace pbr
