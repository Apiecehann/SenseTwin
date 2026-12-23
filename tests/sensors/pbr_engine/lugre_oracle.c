/* Test-only oracle: authoritative SDT C plus checkpoint accessors. */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* The SDT snapshot omits its JSON submodule. JSON is unused by this oracle. */
#define SDT_JSON_H
#define _SDT_GET_PARAM_FROM_JSON(...)
#define _SDT_SET_PARAM_FROM_JSON(...)
#define _SDT_SET_DOUBLE_FROM_JSON(...)
#define _SDT_SET_UNSAFE_PARAM_FROM_JSON(...)
typedef enum {
  json_null, json_object, json_array, json_integer, json_double, json_string,
  json_boolean
} json_type;
typedef struct json_value {
  json_type type;
  union {
    int boolean;
    int integer;
    double dbl;
    struct { char *ptr; } string;
    struct { struct json_value **values; int length; } array;
  } u;
} json_value;
json_value *json_object_new(int size);
json_value *json_array_new(int size);
json_value *json_integer_new(int value);
json_value *json_double_new(double value);
json_value *json_string_new(const char *value);
void json_object_push(json_value *obj, const char *key, json_value *value);
void json_array_push(json_value *array, json_value *value);
void json_builder_free(json_value *value);
const json_value *SDTJSON_object_get_by_key(const json_value *x,
                                            const char *key);
double SDTJSON_array_get_number(const json_value *x, unsigned int idx,
                                double fallback);

#include "SDTCommon.c"
#include "SDTResonators.c"
#include "SDTInteractors.c"
#include "SDTStructs.c"
#include "SDTOscillators.c"

json_value *json_object_new(int size) { return NULL; }
json_value *json_array_new(int size) { return NULL; }
json_value *json_integer_new(int value) { return NULL; }
json_value *json_double_new(double value) { return NULL; }
json_value *json_string_new(const char *value) { return NULL; }
void json_object_push(json_value *obj, const char *key, json_value *value) {}
void json_array_push(json_value *array, json_value *value) {}
void json_builder_free(json_value *value) {}
const json_value *SDTJSON_object_get_by_key(const json_value *x,
                                            const char *key) { return NULL; }
double SDTJSON_array_get_number(const json_value *x, unsigned int idx,
                                double fallback) { return fallback; }

typedef struct {
  SDTResonator *guide;
  SDTResonator *body;
  SDTInteractor *contact;
  double quasi_static;
  double hp_ic1;
  double hp_ic2;
  double filter_a1;
  double filter_a2;
  double filter_a3;
  double cap_slope;
  double alpha;
  double release;
  double work;
} OracleVoice;

static double clip(double x, double lo, double hi) {
  return fmin(hi, fmax(lo, x));
}

static void configure_modes(SDTResonator *body, const double *modes, int count,
                            double sample_rate) {
  int k;
  for (k = 0; k < count; k++) {
    const double *row = modes + 4 * k;
    const double hz = row[0];
    const double mass = fmax(row[2], 5.0e-4);
    const double rt60 = fmax(row[1], 2.0e-4);
    const double decay = 2.0 * rt60 / log(1000.0);
    SDTResonator_setFrequency(body, k, hz);
    SDTResonator_setDecay(body, k, decay);
    SDTResonator_setWeight(body, k, mass);
    SDTResonator_setGain(body, 0, k, fmax(row[3], 1.0e-9));
  }
  SDTResonator_setFragmentSize(body, 1.0);
  SDTResonator_setActiveModes(body, count);
}

static void configure_guide(SDTResonator *guide) {
  SDTResonator_setFrequency(guide, 0, 0.0);
  SDTResonator_setDecay(guide, 0, 0.0);
  SDTResonator_setWeight(guide, 0, 1.0);
  SDTResonator_setGain(guide, 0, 0, 1.0);
  SDTResonator_setFragmentSize(guide, 1.0);
  SDTResonator_setActiveModes(guide, 1);
}

static void filter_configure(OracleVoice *voice, double sample_rate) {
  const double hi = 0.42 * sample_rate;
  const double lo = fmin(45.0, hi * 0.5);
  const double fc = clip(185.0, lo, hi);
  const double g = tan(SDT_PI * fc / sample_rate);
  const double k = 1.0 / 0.707;
  const double a1 = 1.0 / (1.0 + g * (g + k));
  voice->hp_ic1 = 0.0;
  voice->hp_ic2 = 0.0;
  voice->filter_a1 = a1;
  voice->filter_a2 = g * a1;
  voice->filter_a3 = g * g * a1;
}

static OracleVoice *voice_new(const double *modes, int count,
                              const double *p, double sample_rate) {
  OracleVoice *voice = (OracleVoice *)calloc(1, sizeof(OracleVoice));
  voice->guide = SDTResonator_new(1, 1);
  voice->body = SDTResonator_new(count, 1);
  voice->contact = SDTFriction_new();
  configure_guide(voice->guide);
  configure_modes(voice->body, modes, count, sample_rate);
  SDTInteractor_setFirstResonator(voice->contact, voice->guide);
  SDTInteractor_setSecondResonator(voice->contact, voice->body);
  SDTFriction_setStaticCoefficient(voice->contact, clip(p[0], 0.0, 1.2));
  SDTFriction_setDynamicCoefficient(voice->contact,
                                    clip(p[1], 0.0, clip(p[0], 0.0, 1.2)));
  SDTFriction_setStribeckVelocity(voice->contact, fmax(p[2], 0.003));
  SDTFriction_setBreakAway(voice->contact, clip(p[3], 0.02, 0.95));
  SDTFriction_setStiffness(voice->contact, clip(p[4], 20.0, 2.5e5));
  SDTFriction_setDissipation(voice->contact, clip(p[5], 0.2, 5.0e3));
  SDTFriction_setViscosity(voice->contact, fmax(p[6], 0.0));
  SDTFriction_setNoisiness(voice->contact, clip(p[7], 0.0, 1.0));
  voice->cap_slope = 2.5 * fmax(clip(p[0], 0.0, 1.2),
                                clip(p[1], 0.0, clip(p[0], 0.0, 1.2)));
  voice->alpha = 1.0 - exp(-1.0 / (0.004 * sample_rate));
  voice->release = pow(0.98, 48000.0 / sample_rate);
  filter_configure(voice, sample_rate);
  return voice;
}

static void voice_free(OracleVoice *voice) {
  SDTFriction_free(voice->contact);
  SDTResonator_free(voice->body);
  SDTResonator_free(voice->guide);
  free(voice);
}

static void separate(OracleVoice *voice) {
  voice->quasi_static *= voice->release;
  SDTResonator_setVelocity(voice->guide, 0, 0.0);
  SDTFriction_setNormalForce(voice->contact, 0.0);
  (void)SDTInteractor_computeForce(voice->contact);
  SDTResonator_applyForce(voice->body, 0, 0.0);
}

static void load(OracleVoice *voice, double velocity, double normal) {
  double raw, bounded, cap, force, dynamic;
  SDTResonator_setVelocity(voice->guide, 0, velocity);
  SDTFriction_setNormalForce(voice->contact, normal);
  raw = SDTInteractor_computeForce(voice->contact);
  bounded = isfinite(raw) ? raw : 0.0;
  cap = voice->cap_slope * normal + 0.5;
  force = clip(bounded, -cap, cap);
  voice->quasi_static += voice->alpha * (force - voice->quasi_static);
  voice->work -= velocity * force * SDT_timeStep;
  dynamic = force - voice->quasi_static;
  SDTResonator_applyForce(voice->body, 0, -dynamic);
}

static double radiated(OracleVoice *voice) {
  double velocity = SDTResonator_getVelocity(voice->body, 0);
  double v3, v1, v2;
  if (!isfinite(velocity)) velocity = 0.0;
  v3 = velocity - voice->hp_ic2;
  v1 = voice->filter_a1 * voice->hp_ic1 + voice->filter_a2 * v3;
  v2 = voice->hp_ic2 + voice->filter_a2 * voice->hp_ic1
       + voice->filter_a3 * v3;
  voice->hp_ic1 = 2.0 * v1 - voice->hp_ic1;
  voice->hp_ic2 = 2.0 * v2 - voice->hp_ic2;
  return velocity - v2;
}

static void save_resonator(double *out, SDTResonator *resonator, int row,
                           int count) {
  int k;
  for (k = 0; k < count; k++) {
    out[4 * (row + k)] = resonator->p0[k];
    out[4 * (row + k) + 1] = resonator->p1[k];
    out[4 * (row + k) + 2] = resonator->v[k];
    out[4 * (row + k) + 3] = resonator->f[k];
  }
}

static void restore_resonator(const double *in, SDTResonator *resonator,
                              int row, int count) {
  int k;
  for (k = 0; k < count; k++) {
    resonator->p0[k] = in[4 * (row + k)];
    resonator->p1[k] = in[4 * (row + k) + 1];
    resonator->v[k] = in[4 * (row + k) + 2];
    resonator->f[k] = in[4 * (row + k) + 3];
  }
}

static int frictionless(const double *params, int mode_count, int sample_count,
                        double *audio, double *final_state,
                        double *final_aux) {
  if (params[0] != 0.0 || params[1] != 0.0) return 0;
  memset(audio, 0, sample_count * sizeof(double));
  memset(final_state, 0, 4 * (mode_count + 1) * sizeof(double));
  memset(final_aux, 0, 5 * sizeof(double));
  return 1;
}

static void restore_checkpoint(OracleVoice *voice, int mode_count,
                               const double *initial_state,
                               const double *initial_aux) {
  SDTFriction *friction = (SDTFriction *)voice->contact->state;
  restore_resonator(initial_state, voice->guide, 0, 1);
  restore_resonator(initial_state, voice->body, 1, mode_count);
  friction->z = initial_aux[0];
  voice->contact->energy = initial_aux[1];
  voice->quasi_static = initial_aux[2];
  voice->hp_ic1 = initial_aux[3];
  voice->hp_ic2 = initial_aux[4];
}

static void render_loop(OracleVoice *voice, const double *slip,
                        const double *normal, int sample_count,
                        double *audio) {
  int i;
  for (i = 0; i < sample_count; i++) {
    if (fmax(normal[i], 0.0) <= 1.0e-7) separate(voice);
    else load(voice, slip[i], fmax(normal[i], 0.0));
    SDTResonator_dsp(voice->body);
    audio[i] = radiated(voice);
  }
}

__declspec(dllexport)
int lugre_oracle_render(const double *slip, const double *normal,
                        const double *modes, int mode_count, int sample_count,
                        const double *params, double sample_rate,
                        const double *initial_state, const double *initial_aux,
                        int has_initial, double *audio, double *final_state,
                        double *final_aux) {
  OracleVoice *voice;
  SDTFriction *friction;
  if (frictionless(params, mode_count, sample_count, audio, final_state,
                   final_aux)) return 0;
  SDT_setSampleRate(sample_rate);
  voice = voice_new(modes, mode_count, params, sample_rate);
  friction = (SDTFriction *)voice->contact->state;
  if (has_initial) {
    restore_checkpoint(voice, mode_count, initial_state, initial_aux);
  }
  render_loop(voice, slip, normal, sample_count, audio);
  save_resonator(final_state, voice->guide, 0, 1);
  save_resonator(final_state, voice->body, 1, mode_count);
  final_aux[0] = friction->z;
  final_aux[1] = voice->contact->energy;
  final_aux[2] = voice->quasi_static;
  final_aux[3] = voice->hp_ic1;
  final_aux[4] = voice->hp_ic2;
  final_aux[5] = voice->work;
  voice_free(voice);
  return 0;
}
