/**
 * @file adamw_limits.h
 * @brief Which settings and which steps are allowed: within these limits, no number of a step can
 *   overflow.
 *
 * adamw_state_create() asks for the settings, and adamw_step() for each step.
 */

#ifndef ADAMW_LIMITS_H
#define ADAMW_LIMITS_H

#include "../include/adamw.h"

/**
 * Tell whether both settings are within their limits, each alone and together.
 *
 * @param const struct adamw_settings *settings
 *   The settings.
 *
 * @return int
 *   1 when they are, otherwise 0; a NaN never is.
 */
int adamw_internal_settings_are_valid(const struct adamw_settings *settings);

/**
 * Tell whether a step can be taken: nothing is missing, and every value is within its limits.
 *
 * @param const struct adamw_state *state
 *   The state, or NULL.
 * @param const double *parameters
 *   The parameters, or NULL.
 * @param const double *gradient
 *   The gradient, or NULL.
 *
 * @return int
 *   1 when it can, otherwise 0.
 */
int adamw_internal_step_is_allowed(const struct adamw_state *state, const double *parameters, const double *gradient);

#endif // ADAMW_LIMITS_H
