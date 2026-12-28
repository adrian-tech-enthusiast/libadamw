/**
 * @file adamw_limits.h
 * @brief Which settings and which steps are allowed: within these limits, no number of a step can
 *   overflow.
 *
 * adamw_state_create() asks for the settings. For a step, adamw_step() asks adamw_can_step(),
 * which stands in adamw.h, because a program may ask it too.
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

#endif // ADAMW_LIMITS_H
