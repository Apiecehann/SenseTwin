// C ABI of the SDT-free principled impact kernel.
#include "principled_kernel.h"

PBR_ABI int sdt_pbr_render_principled_impacts(
    const double *modes_a, int n_modes_a, const double *ev_pickup_a,
    const double *modes_b, int n_modes_b, const double *ev_pickup_b,
    const double *events, int n_events, const double *seating_decay,
    double sample_rate,
    double *out_audio, double *out_force, double *out_dforce_dt,
    double *event_force, double *event_dforce_dt, int pulse_stride,
    int n_samples
) {
    try {
        return pbr::render_principled_impacts_impl(
            modes_a, n_modes_a, nullptr, ev_pickup_a,
            modes_b, n_modes_b, nullptr, ev_pickup_b,
            events, n_events, seating_decay, sample_rate,
            out_audio, out_force, out_dforce_dt,
            event_force, event_dforce_dt, pulse_stride, n_samples
        );
    } catch (...) {
        return -99;
    }
}

PBR_ABI int sdt_pbr_render_principled_impacts_quad(
    const double *modes_a, int n_modes_a, const double *quad_a,
    const double *ev_pickup_a,
    const double *modes_b, int n_modes_b, const double *quad_b,
    const double *ev_pickup_b,
    const double *events, int n_events, const double *seating_decay,
    double sample_rate,
    double *out_audio, double *out_force, double *out_dforce_dt,
    double *event_force, double *event_dforce_dt, int pulse_stride,
    int n_samples
) {
    try {
        return pbr::render_principled_impacts_impl(
            modes_a, n_modes_a, quad_a, ev_pickup_a,
            modes_b, n_modes_b, quad_b, ev_pickup_b,
            events, n_events, seating_decay, sample_rate,
            out_audio, out_force, out_dforce_dt,
            event_force, event_dforce_dt, pulse_stride, n_samples
        );
    } catch (...) {
        return -99;
    }
}

PBR_ABI int sdt_pbr_render_principled_bank_from_pulses(
    const double *modes, int n_modes, const double *quad,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *pickup, const double *events,
    int n_events, const double *seating_decay, double sample_rate,
    double *out_audio, const double *pulses, int pulse_stride, int n_samples
) {
    try {
        return pbr::render_principled_bank_from_pulses_impl(
            modes, n_modes, quad, listener_real, listener_imag,
            listener_stride, pickup, events, n_events, seating_decay,
            sample_rate, out_audio, pulses, pulse_stride, n_samples
        );
    } catch (...) {
        return -99;
    }
}

PBR_ABI int sdt_pbr_render_principled_bank_from_tracks(
    const double *modes, int n_modes, const double *quad,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *drive_tracks, double sample_rate,
    double *out_audio, int n_samples
) {
    try {
        return pbr::render_principled_bank_from_tracks_impl(
            modes, n_modes, quad, listener_real, listener_imag,
            listener_stride, drive_tracks, sample_rate, out_audio, n_samples
        );
    } catch (...) {
        return -99;
    }
}

PBR_ABI int sdt_pbr_render_principled_impacts_quad_listener(
    const double *modes_a, int n_modes_a, const double *quad_a,
    const double *listener_real_a, const double *listener_imag_a,
    int listener_stride, const double *pickup_a,
    const double *modes_b, int n_modes_b, const double *quad_b,
    const double *listener_real_b, const double *listener_imag_b,
    const double *pickup_b, const double *events, int n_events,
    const double *seating_decay, double sample_rate,
    double *out_listener_audio, double *out_force, double *out_dforce_dt,
    double *event_force, double *event_dforce_dt, int pulse_stride,
    int n_samples
) {
    try {
        return pbr::render_principled_impacts_impl(
            modes_a, n_modes_a, quad_a, pickup_a,
            modes_b, n_modes_b, quad_b, pickup_b,
            events, n_events, seating_decay, sample_rate,
            out_listener_audio, out_force, out_dforce_dt,
            event_force, event_dforce_dt, pulse_stride, n_samples,
            listener_real_a, listener_imag_a,
            listener_real_b, listener_imag_b, listener_stride, true
        );
    } catch (...) {
        return -99;
    }
}
