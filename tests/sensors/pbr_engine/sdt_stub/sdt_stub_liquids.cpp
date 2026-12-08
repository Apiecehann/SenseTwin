// Stub SDT liquids. Every setter is inert and both generators return silence.
#include <cstdlib>

#include "SDT/SDTLiquids.h"

extern "C" {

struct SDTBubble {
    int index;
};

SDTBubble *SDTBubble_new(void) {
    SDTBubble *bubble =
        static_cast<SDTBubble *>(std::malloc(sizeof(SDTBubble)));
    if (bubble != nullptr) bubble->index = 0;
    return bubble;
}

void SDTBubble_free(SDTBubble *bubble) { std::free(bubble); }

void SDTBubble_setRadius(SDTBubble *bubble, double value) {
    (void)bubble;
    (void)value;
}

void SDTBubble_setDepth(SDTBubble *bubble, double value) {
    (void)bubble;
    (void)value;
}

void SDTBubble_setRiseFactor(SDTBubble *bubble, double value) {
    (void)bubble;
    (void)value;
}

void SDTBubble_trigger(SDTBubble *bubble) { (void)bubble; }

void SDTBubble_normAmp(SDTBubble *bubble) { (void)bubble; }

double SDTBubble_dsp(SDTBubble *bubble) {
    (void)bubble;
    return 0.0;
}

struct SDTFluidFlow {
    int index;
};

SDTFluidFlow *SDTFluidFlow_new(int index) {
    SDTFluidFlow *flow =
        static_cast<SDTFluidFlow *>(std::malloc(sizeof(SDTFluidFlow)));
    if (flow != nullptr) flow->index = index;
    return flow;
}

void SDTFluidFlow_free(SDTFluidFlow *flow) { std::free(flow); }

void SDTFluidFlow_setMaxRadius(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setMinRadius(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setExpRadius(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setMinDepth(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setMaxDepth(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setExpDepth(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setRiseFactor(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setRiseCutoff(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

void SDTFluidFlow_setAvgRate(SDTFluidFlow *flow, double value) {
    (void)flow;
    (void)value;
}

double SDTFluidFlow_dsp(SDTFluidFlow *flow) {
    (void)flow;
    return 0.0;
}

}  // extern "C"
