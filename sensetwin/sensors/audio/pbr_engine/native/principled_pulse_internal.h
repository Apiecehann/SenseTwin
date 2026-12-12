// Internal transactional contact-row scheduling; contact math is unchanged.
#pragma once

#include <cstddef>

#include "principled_plan.h"

namespace pbr {

bool impact_event_row_is_valid(const double *event, double sample_rate,
                               int n_samples);

// Render independent rows in parallel, then mix force channels by event index.
int render_impact_event_pulses(Plan &plan);

// Stage both tables within budget and publish only after every row succeeds.
int prepare_impact_pulse_tables(Plan &plan, size_t scratch_budget);

}  // namespace pbr
