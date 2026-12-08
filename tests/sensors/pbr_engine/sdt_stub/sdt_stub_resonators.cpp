// Stub SDT resonators. Setters are inert; the velocity pair round-trips so the
// friction voice can see the guide slip it was given.
#include <cstdlib>

#include "SDT/SDTResonators.h"

extern "C" {

struct SDTResonator {
    int n_modes;
    double velocity;
};

SDTResonator *SDTResonator_new(int n_modes, int n_pickups) {
    (void)n_pickups;
    SDTResonator *resonator =
        static_cast<SDTResonator *>(std::malloc(sizeof(SDTResonator)));
    if (resonator != nullptr) {
        resonator->n_modes = n_modes;
        resonator->velocity = 0.0;
    }
    return resonator;
}

void SDTResonator_free(SDTResonator *resonator) { std::free(resonator); }

void SDTResonator_dsp(SDTResonator *resonator) { (void)resonator; }

void SDTResonator_setFrequency(SDTResonator *resonator, int mode,
                               double value) {
    (void)resonator;
    (void)mode;
    (void)value;
}

void SDTResonator_setDecay(SDTResonator *resonator, int mode, double value) {
    (void)resonator;
    (void)mode;
    (void)value;
}

void SDTResonator_setWeight(SDTResonator *resonator, int mode, double value) {
    (void)resonator;
    (void)mode;
    (void)value;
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
    (void)resonator;
    (void)value;
}

void SDTResonator_setVelocity(SDTResonator *resonator, int index,
                              double value) {
    (void)index;
    if (resonator != nullptr) resonator->velocity = value;
}

double SDTResonator_getVelocity(SDTResonator *resonator, int index) {
    (void)index;
    return resonator == nullptr ? 0.0 : resonator->velocity;
}

void SDTResonator_applyForce(SDTResonator *resonator, int index,
                             double value) {
    (void)resonator;
    (void)index;
    (void)value;
}

}  // extern "C"
