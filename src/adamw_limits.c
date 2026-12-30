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
 * @file adamw_limits.c
 * @brief Which settings and which steps are allowed: within these limits, no number of a step can
 *   overflow.
 *
 * - **The settings:** the learning rate is above 0 and at most 1e100, and its product with the
 *   weight decay is below 1.
 * - **A step:** each value of the gradient is at most 1e154 in size, and each parameter is
 *   finite.
 *
 * So every number of a step stays finite, and nothing has to be checked after it. This holds
 * while numbers are rounded to the nearest one, which is the default:
 *
 * - The corrected second moment is a weighted mean of squared gradients, so it is at
 *   most 1e308. The corrected first moment is one of gradients: at most 1e154.
 * - The corrected first moment is at most 7.2703 times the root of the corrected second
 *   one. That is the inequality of Cauchy and Schwarz for the weights of the two means.
 * - It needs the squares of the gradients. That of a gradient below about 1e-152 loses digits,
 *   and below about 1e-161 nothing of it is left. The first moment of such gradients is at most
 *   1e-152, and epsilon alone keeps its quotient at 1e-144 or below.
 * - So Adam moves a parameter by at most 7.28 times the learning rate, which is 7.2703
 *   rounded up, and that is 7.28e100.
 * - The weight decay only makes a parameter smaller, and 7.28e100 is far less than
 *   half of the last bit of DBL_MAX. So even that parameter stays finite.
 */

#include <float.h>
#include <limits.h>
#include <stddef.h>
#include <num.h>
#include "../include/adamw.h"
#include "adamw_limits.h"
#include "adamw_state.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libadamw needs an int of 32 bits: it counts the values of a block");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libadamw needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
int adamw_internal_settings_are_valid(const struct adamw_settings *settings) {
  double learning_rate = settings->learning_rate;
  double weight_decay = settings->weight_decay;
  int is_learning_rate_valid = learning_rate > 0.0 && learning_rate <= ADAMW_LARGEST_LEARNING_RATE;

  // From 1 on, a step takes all of a parameter away, or turns its sign.
  double decayed_part = learning_rate * weight_decay;
  int is_weight_decay_valid = weight_decay >= 0.0 && decayed_part < 1.0;
  return is_learning_rate_valid != 0 && is_weight_decay_valid != 0;
}

/** {@inheritdoc} */
int adamw_can_step(const struct adamw_state *state, const double *parameters, const double *gradient) {
  if (state == NULL || parameters == NULL || gradient == NULL) {
    return 0;
  }
  size_t count = (size_t)state->parameter_count;
  if (!num_are_within(gradient, ADAMW_LARGEST_GRADIENT, count)) {
    return 0;
  }
  return num_are_finite(parameters, count);
}
