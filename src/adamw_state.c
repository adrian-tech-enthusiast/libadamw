/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file adamw_state.c
 * @brief Create and free the state of a block, which holds what a step leaves for the next one.
 */

#include <stddef.h>
#include <allocator.h>
#include "../include/adamw.h"
#include "adamw_limits.h"
#include "adamw_state.h"

/** {@inheritdoc} */
struct adamw_state* adamw_state_create(int parameter_count, const struct adamw_settings *settings) {
  if (parameter_count < 1 || settings == NULL || !adamw_internal_settings_are_valid(settings)) {
    return NULL;
  }
  struct adamw_state *state = allocator_allocate(1, sizeof(*state));
  if (state == NULL) {
    return NULL;
  }
  state->parameter_count = parameter_count;
  state->settings = *settings;
  state->step_count = 0;
  state->first_moment = allocator_allocate_zeroed((size_t)parameter_count, sizeof(double));
  state->second_moment = allocator_allocate_zeroed((size_t)parameter_count, sizeof(double));
  if (state->first_moment == NULL || state->second_moment == NULL) {
    adamw_state_destroy(state);
    return NULL;
  }
  return state;
}

/** {@inheritdoc} */
void adamw_state_destroy(struct adamw_state *state) {
  if (state == NULL) {
    return;
  }
  allocator_free(state->first_moment);
  allocator_free(state->second_moment);
  allocator_free(state);
}
