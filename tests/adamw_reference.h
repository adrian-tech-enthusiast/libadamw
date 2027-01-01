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
 * @file adamw_reference.h
 * @brief A second AdamW step, as plain as the paper writes it, to compare the library with.
 */

#ifndef ADAMW_REFERENCE_H
#define ADAMW_REFERENCE_H

#include <stddef.h>
#include "../include/adamw.h"

/**
 * The number of parameters of the reference.
 */
#define REFERENCE_SIZE 5

/**
 * The state of the reference. All of it starts at 0, but for the settings.
 */
struct adamw_reference {

  /**
   * The settings.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;

  /**
   * The number of steps so far, t.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * The first moments, m.
   *
   * @var double first_moment[REFERENCE_SIZE].
   */
  double first_moment[REFERENCE_SIZE];

  /**
   * The second moments, v.
   *
   * @var double second_moment[REFERENCE_SIZE].
   */
  double second_moment[REFERENCE_SIZE];
};

/**
 * Take a step of the reference: lines 4, 7 to 10 and 12 of algorithm 2 of Loshchilov and Hutter.
 *
 * @param struct adamw_reference *reference
 *   The state.
 * @param double *parameters
 *   The parameters, REFERENCE_SIZE of them, which change in place.
 * @param const double *gradient
 *   The gradient, one value for each parameter.
 */
void adamw_reference_step(struct adamw_reference *reference, double *parameters, const double *gradient);

#endif // ADAMW_REFERENCE_H
