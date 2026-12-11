// Deterministic LuGre stand-in used only by instrumented bridge tests.
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "SDT/SDTInteractors.h"

extern "C" {

struct SDTInteractor {
    SDTResonator *guide;
    SDTResonator *body;
    double normal_force;
    double dynamic_coefficient;
};

SDTInteractor *SDTFriction_new(void) {
    auto *friction = static_cast<SDTInteractor *>(
        std::malloc(sizeof(SDTInteractor)));
    if (friction != nullptr) {
        friction->guide = nullptr;
        friction->body = nullptr;
        friction->normal_force = 0.0;
        friction->dynamic_coefficient = 0.35;
    }
    return friction;
}

void SDTFriction_free(SDTInteractor *friction) { std::free(friction); }

void SDTInteractor_setFirstResonator(SDTInteractor *interactor,
                                     SDTResonator *resonator) {
    if (interactor != nullptr) interactor->guide = resonator;
}

void SDTInteractor_setSecondResonator(SDTInteractor *interactor,
                                      SDTResonator *resonator) {
    if (interactor != nullptr) interactor->body = resonator;
}

void SDTInteractor_setFirstPoint(SDTInteractor *interactor, int index) {
    (void)interactor;
    (void)index;
}

void SDTInteractor_setSecondPoint(SDTInteractor *interactor, int index) {
    (void)interactor;
    (void)index;
}

double SDTInteractor_computeForce(SDTInteractor *interactor) {
    if (interactor == nullptr) return 0.0;
    const double slip = SDTResonator_getVelocity(interactor->guide, 0);
    const double bounded_slip = std::clamp(slip, -1.0, 1.0);
    return interactor->normal_force * interactor->dynamic_coefficient
        * std::tanh(bounded_slip);
}

void SDTFriction_setStaticCoefficient(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setDynamicCoefficient(SDTInteractor *friction, double value) {
    if (friction != nullptr) friction->dynamic_coefficient = value;
}

void SDTFriction_setStribeckVelocity(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setBreakAway(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setStiffness(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setDissipation(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setViscosity(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setNoisiness(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setNormalForce(SDTInteractor *friction, double value) {
    if (friction != nullptr) friction->normal_force = value;
}

}  // extern "C"
