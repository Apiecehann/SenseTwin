#pragma once

namespace pbr {
template<typename T>
void section(const T *b, const T *a, int order,
             T *signal, int count, T *state) {
    for (int i = 0; i < count; ++i) {
        const T x = signal[i];
        const T y = state[0] + x * b[0];
        for (int k = 1; k < order; ++k) {
            state[k - 1] = state[k] + x * b[k] - y * a[k];
        }
        state[order - 1] = x * b[order] - y * a[order];
        signal[i] = y;
    }
}

}  // namespace pbr
