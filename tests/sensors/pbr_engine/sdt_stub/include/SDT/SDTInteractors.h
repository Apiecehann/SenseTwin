// Stub SDT interactor: the calls the PBR bridge makes on the LuGre contact.
// See SDTCommon.h for what this stub does and does not prove.
#pragma once

#include "SDTResonators.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SDTInteractor SDTInteractor;

// SDT's friction model is exposed through the interactor handle, so the two
// names refer to the same object.
typedef SDTInteractor SDTFriction;

SDTInteractor *SDTFriction_new(void);
void SDTFriction_free(SDTInteractor *friction);
void SDTInteractor_setFirstResonator(SDTInteractor *interactor,
                                     SDTResonator *resonator);
void SDTInteractor_setSecondResonator(SDTInteractor *interactor,
                                      SDTResonator *resonator);
void SDTInteractor_setFirstPoint(SDTInteractor *interactor, int index);
void SDTInteractor_setSecondPoint(SDTInteractor *interactor, int index);
double SDTInteractor_computeForce(SDTInteractor *interactor);
void SDTFriction_setStaticCoefficient(SDTInteractor *friction, double value);
void SDTFriction_setDynamicCoefficient(SDTInteractor *friction, double value);
void SDTFriction_setStribeckVelocity(SDTInteractor *friction, double value);
void SDTFriction_setBreakAway(SDTInteractor *friction, double value);
void SDTFriction_setStiffness(SDTInteractor *friction, double value);
void SDTFriction_setDissipation(SDTInteractor *friction, double value);
void SDTFriction_setViscosity(SDTInteractor *friction, double value);
void SDTFriction_setNoisiness(SDTInteractor *friction, double value);
void SDTFriction_setNormalForce(SDTInteractor *friction, double value);

#ifdef __cplusplus
}
#endif
