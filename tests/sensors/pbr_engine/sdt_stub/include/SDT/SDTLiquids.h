// Stub SDT liquid model: the calls the PBR bridge makes on bubbles and flow.
// See SDTCommon.h for what this stub does and does not prove.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SDTBubble SDTBubble;
typedef struct SDTFluidFlow SDTFluidFlow;

SDTBubble *SDTBubble_new(void);
void SDTBubble_free(SDTBubble *bubble);
void SDTBubble_setRadius(SDTBubble *bubble, double value);
void SDTBubble_setDepth(SDTBubble *bubble, double value);
void SDTBubble_setRiseFactor(SDTBubble *bubble, double value);
void SDTBubble_trigger(SDTBubble *bubble);
void SDTBubble_normAmp(SDTBubble *bubble);
double SDTBubble_dsp(SDTBubble *bubble);

SDTFluidFlow *SDTFluidFlow_new(int index);
void SDTFluidFlow_free(SDTFluidFlow *flow);
void SDTFluidFlow_setMaxRadius(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setMinRadius(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setExpRadius(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setMinDepth(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setMaxDepth(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setExpDepth(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setRiseFactor(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setRiseCutoff(SDTFluidFlow *flow, double value);
void SDTFluidFlow_setAvgRate(SDTFluidFlow *flow, double value);
double SDTFluidFlow_dsp(SDTFluidFlow *flow);

#ifdef __cplusplus
}
#endif
