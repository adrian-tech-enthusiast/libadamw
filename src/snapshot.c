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
 * @file snapshot.c
 * @brief A training that is stopped, and goes on later.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator_overlap.h>
#include <num.h>
#include "../include/adamw.h"
#include "state.h"

/**
 * The most steps that a snapshot may have: up to 2^53, a double holds each whole number exactly.
 */
#define MOST_STEPS (UINT64_C(1) << 53)

/**
 * The largest first moment that a snapshot may have. An average is at most as large as its largest
 * gradient, but for its rounding, so the factor 2 is more than enough.
 */
#define LARGEST_FIRST_MOMENT (2.0 * ADAMW_LARGEST_GRADIENT)

/**
 * Tell whether a snapshot has its two arrays, each for itself and with as many values as an
 * optimizer.
 *
 * @param const struct adamw *adamw
 *   The optimizer, or NULL.
 * @param const struct adamw_snapshot *snapshot
 *   The snapshot, or NULL.
 *
 * @return enum adamw_status
 *   ADAMW_OK when it does.
 */
static enum adamw_status check_arrays(const struct adamw *adamw, const struct adamw_snapshot *snapshot) {
  if (adamw == NULL || snapshot == NULL) {
    return ADAMW_BAD_ARGUMENT;
  }
  if (snapshot->first_moments == NULL || snapshot->second_moments == NULL) {
    return ADAMW_BAD_ARGUMENT;
  }
  if (snapshot->value_count != adamw->value_count) {
    return ADAMW_WRONG_FORM;
  }
  size_t size = adamw->value_count * sizeof(double);
  return allocator_are_overlapping(snapshot->first_moments, size, snapshot->second_moments, size) ? ADAMW_BAD_ARGUMENT : ADAMW_OK;
}

/**
 * Tell whether steps can have left the numbers of a snapshot behind.
 *
 * @param const struct adamw_snapshot *snapshot
 *   The snapshot, with both arrays.
 *
 * @return enum adamw_status
 *   ADAMW_OK when they can.
 */
static enum adamw_status check_moments(const struct adamw_snapshot *snapshot) {
  size_t count = snapshot->value_count;
  if (!num_are_finite(snapshot->first_moments, count) || !num_are_finite(snapshot->second_moments, count)) {
    return ADAMW_NOT_FINITE;
  }
  bool is_first_small = num_are_within(LARGEST_FIRST_MOMENT, snapshot->first_moments, count);
  if (!is_first_small || !num_are_finite_non_negative(snapshot->second_moments, count) || snapshot->step_count > MOST_STEPS) {
    return ADAMW_WRONG_FORM;
  }
  double largest_first = num_largest_magnitude(snapshot->first_moments, count);
  double largest_second = num_largest(snapshot->second_moments, count);
  bool has_moments = (largest_first > 0.0 || largest_second > 0.0);
  return (snapshot->step_count == 0 && has_moments) ? ADAMW_WRONG_FORM : ADAMW_OK;
}

/** {@inheritdoc} */
enum adamw_status adamw_take_snapshot(const struct adamw *adamw, struct adamw_snapshot *snapshot) {
  enum adamw_status status = check_arrays(adamw, snapshot);
  if (status != ADAMW_OK) {
    return status;
  }
  num_copy(adamw->first_moments, snapshot->first_moments, adamw->value_count);
  num_copy(adamw->second_moments, snapshot->second_moments, adamw->value_count);
  snapshot->settings = adamw->settings;
  snapshot->step_count = adamw->step_count;
  return ADAMW_OK;
}

/** {@inheritdoc} */
enum adamw_status adamw_restore_snapshot(struct adamw *adamw, const struct adamw_snapshot *snapshot) {
  enum adamw_status status = check_arrays(adamw, snapshot);
  if (status == ADAMW_OK) {
    status = adamw_check_settings(&snapshot->settings);
  }
  if (status == ADAMW_OK) {
    status = check_moments(snapshot);
  }
  if (status != ADAMW_OK) {
    return status;
  }
  num_copy(snapshot->first_moments, adamw->first_moments, adamw->value_count);
  num_copy(snapshot->second_moments, adamw->second_moments, adamw->value_count);
  adamw->settings = snapshot->settings;
  adamw->step_count = snapshot->step_count;
  return ADAMW_OK;
}
