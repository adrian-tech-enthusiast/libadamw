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
 * @file adamw_step.c
 * @brief The step: algorithm 2 of Loshchilov and Hutter, in the order of its lines.
 *
 * adamw.h has the formulas and the papers. The lines that the comments name are those
 * of that algorithm.
 */

#include <math.h>
#include <stdint.h>
#include "../include/adamw.h"
#include "adamw_limits.h"
#include "adamw_state.h"

/**
 * Give the first moment after a gradient, the moving average of the gradients
 * (line 7): m_t = beta1 * m_(t-1) + (1 - beta1) * g.
 *
 * @param double moment
 *   The moment before, m_(t-1).
 * @param double gradient
 *   The gradient, g.
 *
 * @return double
 *   The new moment, m_t.
 */
static double next_first_moment(double moment, double gradient) {
  double gradient_weight = 1.0 - ADAMW_BETA1;
  double old_part = ADAMW_BETA1 * moment;
  double new_part = gradient_weight * gradient;
  return old_part + new_part;
}

/**
 * Give the second moment after a gradient, the moving average of the squared
 * gradients (line 8): v_t = beta2 * v_(t-1) + (1 - beta2) * g * g.
 *
 * @param double moment
 *   The moment before, v_(t-1).
 * @param double gradient
 *   The gradient, g.
 *
 * @return double
 *   The new moment, v_t.
 */
static double next_second_moment(double moment, double gradient) {
  double gradient_weight = 1.0 - ADAMW_BETA2;
  double squared_gradient = gradient * gradient;
  double old_part = ADAMW_BETA2 * moment;
  double new_part = gradient_weight * squared_gradient;
  return old_part + new_part;
}

/**
 * Add the gradient of a step to both moments of every parameter.
 *
 * @param struct adamw_state *state
 *   The state.
 * @param const double *gradient
 *   The gradient, one value for each parameter.
 */
static void update_moments(struct adamw_state *state, const double *gradient) {
  for (int i = 0; i < state->parameter_count; i++) {
    state->first_moment[i] = next_first_moment(state->first_moment[i], gradient[i]);
    state->second_moment[i] = next_second_moment(state->second_moment[i], gradient[i]);
  }
}

/**
 * Give the correction of a moment, 1 - beta^t (lines 9 and 10). Both moments start at 0,
 * so the first ones are too small, and the division by this number repairs it.
 *
 * @param double beta
 *   The beta of the moment.
 * @param int64_t step_count
 *   The number of steps with this one, t.
 *
 * @return double
 *   The number to divide by.
 */
static double bias_correction(double beta, int64_t step_count) {
  double remaining_weight = pow(beta, (double)step_count);
  return 1.0 - remaining_weight;
}

/**
 * Give the way that Adam moves a parameter (line 12):
 * learning_rate * m_hat / (sqrt(v_hat) + epsilon).
 *
 * @param double learning_rate
 *   The learning rate.
 * @param double first_moment
 *   The corrected first moment, m_hat.
 * @param double second_moment
 *   The corrected second moment, v_hat.
 *
 * @return double
 *   What the parameter loses.
 */
static double adam_step(double learning_rate, double first_moment, double second_moment) {
  double root = sqrt(second_moment);
  double divisor = root + ADAMW_EPSILON;
  double scaled_moment = learning_rate * first_moment;
  return scaled_moment / divisor;
}

/**
 * Move every parameter (line 12): shrink it by the weight decay, and then take the step
 * of Adam away.
 *
 * @param const struct adamw_state *state
 *   The state, with the moments and the number of this step.
 * @param double *parameters
 *   The parameters.
 */
static void move_parameters(const struct adamw_state *state, double *parameters) {
  double learning_rate = state->settings.learning_rate;
  double decayed_part = learning_rate * state->settings.weight_decay;
  double decay_factor = 1.0 - decayed_part;
  double first_correction = bias_correction(ADAMW_BETA1, state->step_count);
  double second_correction = bias_correction(ADAMW_BETA2, state->step_count);
  for (int i = 0; i < state->parameter_count; i++) {
    double first_moment = state->first_moment[i] / first_correction;
    double second_moment = state->second_moment[i] / second_correction;
    double decayed_parameter = parameters[i] * decay_factor;
    parameters[i] = decayed_parameter - adam_step(learning_rate, first_moment, second_moment);
  }
}

/** {@inheritdoc} */
int adamw_step(struct adamw_state *state, double *parameters, const double *gradient) {
  if (!adamw_can_step(state, parameters, gradient)) {
    return 1;
  }

  // Line 4 of the algorithm.
  state->step_count = state->step_count + 1;

  // The moments take the whole gradient before the first parameter changes, because
  // both may be one array.
  update_moments(state, gradient);
  move_parameters(state, parameters);
  return 0;
}
