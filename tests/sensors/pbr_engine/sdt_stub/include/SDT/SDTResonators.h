// Stub SDT resonator: the calls the PBR bridge makes on modal banks.
// See SDTCommon.h for what this stub does and does not prove.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SDTResonator SDTResonator;

SDTResonator *SDTResonator_new(int n_modes, int n_pickups);
void SDTResonator_free(SDTResonator *resonator);
void SDTResonator_dsp(SDTResonator *resonator);
void SDTResonator_setFrequency(SDTResonator *resonator, int mode, double value);
void SDTResonator_setDecay(SDTResonator *resonator, int mode, double value);
void SDTResonator_setWeight(SDTResonator *resonator, int mode, double value);
void SDTResonator_setGain(SDTResonator *resonator, int pickup, int mode,
                          double value);
void SDTResonator_setFragmentSize(SDTResonator *resonator, double value);
void SDTResonator_setActiveModes(SDTResonator *resonator, int value);
void SDTResonator_setVelocity(SDTResonator *resonator, int index,
                              double value);
double SDTResonator_getVelocity(SDTResonator *resonator, int index);
void SDTResonator_applyForce(SDTResonator *resonator, int index,
                             double value);

#ifdef __cplusplus
}
#endif
