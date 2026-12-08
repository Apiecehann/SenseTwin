// Stub SDT interactor. The LuGre contact is inert: it reports zero force and
// keeps the normal force it was given.
#include <cstdlib>

#include "SDT/SDTInteractors.h"

extern "C" {

struct SDTInteractor {
    double normal_force;
};

SDTInteractor *SDTFriction_new(void) {
    SDTInteractor *friction =
        static_cast<SDTInteractor *>(std::malloc(sizeof(SDTInteractor)));
    if (friction != nullptr) friction->normal_force = 0.0;
    return friction;
}

void SDTFriction_free(SDTInteractor *friction) { std::free(friction); }

void SDTInteractor_setFirstResonator(SDTInteractor *interactor,
                                     SDTResonator *resonator) {
    (void)interactor;
    (void)resonator;
}

void SDTInteractor_setSecondResonator(SDTInteractor *interactor,
                                      SDTResonator *resonator) {
    (void)interactor;
    (void)resonator;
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
    (void)interactor;
    return 0.0;
}

void SDTFriction_setStaticCoefficient(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
}

void SDTFriction_setDynamicCoefficient(SDTInteractor *friction, double value) {
    (void)friction;
    (void)value;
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
