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
 * @file step.c
 * @brief One step of all parameters, in the order of the paper's lines.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <num.h>
#include <parameter.h>
#include "../include/adamw.h"
#include "state.h"

/**
 * The numbers of one step that all values of a block share.
 */
struct step_numbers {

  /**
   * The settings.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;

  /**
   * What is left of a parameter after the weight decay: 1 - learning_rate * weight_decay.
   *
   * @var double decay_factor.
   */
  double decay_factor;

  /**
   * What the first moment is divided by, 1 - beta1^t (line 9). Both moments start at 0, so the
   * first ones are too small, and the division repairs it.
   *
   * @var double first_correction.
   */
  double first_correction;

  /**
   * What the second moment is divided by, 1 - beta2^t (line 10).
   *
   * @var double second_correction.
   */
  double second_correction;
};

/**
 * Give the next moving average (lines 7 and 8): beta * average + (1 - beta) * value.
 *
 * @param double beta
 *   The decay of the average.
 * @param double average
 *   The average so far.
 * @param double value
 *   The new value.
 *
 * @return double
 *   The next average.
 */
static double next_average(double beta, double average, double value) {
  double old_part = beta * average;
  double new_part = (1.0 - beta) * value;
  return old_part + new_part;
}

/**
 * Give the correction of a moment, 1 - beta^t.
 *
 * @param double beta
 *   The decay of the moment.
 * @param size_t step_count
 *   The number of steps with this one, t.
 *
 * @return double
 *   The number to divide by.
 */
static double bias_correction(double beta, size_t step_count) {
  double remaining_weight = pow(beta, (double)step_count);
  return 1.0 - remaining_weight;
}

/**
 * Move the parameters of one block: both moments take the gradient, the weight decay shrinks the
 * parameter, and the step of Adam goes away from it (lines 7 to 12).
 *
 * @param const struct step_numbers *numbers
 *   The numbers of the step.
 * @param const struct parameter_block *block
 *   The block.
 * @param double *first_moments
 *   The first moments of its parameters.
 * @param double *second_moments
 *   The second ones.
 */
static void move_block(const struct step_numbers *numbers, const struct parameter_block *block, double *first_moments, double *second_moments) {
  const struct adamw_settings *settings = &numbers->settings;
  for (size_t i = 0; i < block->count; i++) {
    double gradient = block->gradient[i];
    first_moments[i] = next_average(settings->beta1, first_moments[i], gradient);
    second_moments[i] = next_average(settings->beta2, second_moments[i], gradient * gradient);
    double first_moment = first_moments[i] / numbers->first_correction;
    double second_moment = second_moments[i] / numbers->second_correction;
    double divisor = sqrt(second_moment) + settings->epsilon;
    double decayed_parameter = block->values[i] * numbers->decay_factor;
    block->values[i] = decayed_parameter - settings->learning_rate * first_moment / divisor;
  }
}

/**
 * Find a value that a step refuses.
 *
 * @param double limit
 *   The largest size of a value.
 * @param const double *values
 *   The values.
 * @param size_t count
 *   How many there are.
 *
 * @return size_t
 *   The place of the first one, or SIZE_MAX when there is none.
 */
static size_t find_refused_value(double limit, const double *values, size_t count) {
  if (num_are_within(limit, values, count)) {
    return SIZE_MAX;
  }
  size_t place = 0;
  while (num_is_between(values[place], -limit, limit)) {
    place++;
  }
  return place;
}

/**
 * Look at all values of a model before a step.
 *
 * @param const struct adamw *adamw
 *   The optimizer.
 *
 * @return struct adamw_error
 *   The first value that is refused.
 */
static struct adamw_error check_values(const struct adamw *adamw) {
  struct adamw_error error = {.block = SIZE_MAX, .place = SIZE_MAX, .is_in_gradient = false, .value = (double)NAN};
  for (size_t i = 0; i < adamw->block_count; i++) {
    const struct parameter_block *block = &adamw->blocks[i];
    size_t gradient_place = find_refused_value(ADAMW_LARGEST_GRADIENT, block->gradient, block->count);
    size_t value_place = find_refused_value(DBL_MAX, block->values, block->count);
    bool is_in_gradient = (gradient_place != SIZE_MAX);
    size_t place = is_in_gradient ? gradient_place : value_place;
    if (place != SIZE_MAX) {
      error.block = i;
      error.place = place;
      error.is_in_gradient = is_in_gradient;
      error.value = is_in_gradient ? block->gradient[place] : block->values[place];
      return error;
    }
  }
  return error;
}

/**
 * Say why a step is refused.
 *
 * @param const struct adamw_error *error
 *   The first value that is refused.
 *
 * @return enum adamw_status
 *   ADAMW_OK when there is none.
 */
static enum adamw_status status_of(const struct adamw_error *error) {
  if (error->place == SIZE_MAX) {
    return ADAMW_OK;
  }
  return isfinite(error->value) ? ADAMW_TOO_LARGE : ADAMW_NOT_FINITE;
}

/**
 * Move all blocks, whose values have been looked at.
 *
 * @param struct adamw *adamw
 *   The optimizer.
 */
static void move_blocks(struct adamw *adamw) {
  // Line 4 of the algorithm.
  adamw->step_count++;
  const struct adamw_settings *settings = &adamw->settings;
  struct step_numbers numbers = {.settings = *settings};
  numbers.first_correction = bias_correction(settings->beta1, adamw->step_count);
  numbers.second_correction = bias_correction(settings->beta2, adamw->step_count);
  double decayed_part = settings->learning_rate * settings->weight_decay;
  size_t start = 0;
  for (size_t i = 0; i < adamw->block_count; i++) {
    const struct parameter_block *block = &adamw->blocks[i];
    numbers.decay_factor = block->takes_decay ? 1.0 - decayed_part : 1.0;
    move_block(&numbers, block, &adamw->first_moments[start], &adamw->second_moments[start]);
    start += block->count;
  }
}

/** {@inheritdoc} */
enum adamw_status adamw_step(struct adamw *adamw, struct adamw_error *error_out) {
  struct adamw_error error = {.block = SIZE_MAX, .place = SIZE_MAX, .is_in_gradient = false, .value = (double)NAN};
  enum adamw_status status = ADAMW_BAD_ARGUMENT;
  if (adamw != NULL) {
    error = check_values(adamw);
    status = status_of(&error);
  }
  if (error_out != NULL) {
    *error_out = error;
  }
  if (status == ADAMW_OK) {
    move_blocks(adamw);
  }
  return status;
}
