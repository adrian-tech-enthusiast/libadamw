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
 * @file settings.c
 * @brief The settings of the paper, and which settings an optimizer takes.
 *
 * No number of a step can overflow within the limits:
 *
 * 1. A gradient is at most 1e154 in size, so its square is at most 1e308. A moving average is never
 *    larger than the largest number that went in, but for its rounding.
 * 2. The smallest number above 0 that 1 - beta^t can have is 2^-53. So a corrected first moment is
 *    below 2e170, also one that comes from a snapshot. With the largest learning rate and the
 *    smallest epsilon, a step is below 2e290.
 * 3. Half of the distance between the largest double and the one before it is about 1e292. So the
 *    largest parameter minus the largest step is rounded to a finite number.
 */

#include <float.h>
#include <stddef.h>
#include <num.h>
#include "../include/adamw.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise stops here with the
 * message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libadamw needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
struct adamw_settings adamw_default_settings(void) {
  struct adamw_settings settings = {.learning_rate = 0.001, .weight_decay = 0.01, .beta1 = 0.9, .beta2 = 0.999, .epsilon = 1e-8};
  return settings;
}

/** {@inheritdoc} */
enum adamw_status adamw_check_settings(const struct adamw_settings *settings) {
  if (settings == NULL) {
    return ADAMW_BAD_ARGUMENT;
  }

  double learning_rate = settings->learning_rate;
  if (!num_is_between(learning_rate, 0.0, ADAMW_LARGEST_LEARNING_RATE)) {
    return ADAMW_BAD_LEARNING_RATE;
  }
  double decayed_part = learning_rate * settings->weight_decay;
  if (!num_is_finite_non_negative(settings->weight_decay) || decayed_part >= 1.0) {
    return ADAMW_BAD_WEIGHT_DECAY;
  }
  if (!num_is_probability_below_one(settings->beta1) || !num_is_probability_below_one(settings->beta2)) {
    return ADAMW_BAD_BETA;
  }
  return num_is_between(settings->epsilon, ADAMW_SMALLEST_EPSILON, DBL_MAX) ? ADAMW_OK : ADAMW_BAD_EPSILON;
}
