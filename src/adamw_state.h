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
 * @file adamw_state.h
 * @brief What the state of a block holds between its steps.
 *
 * adamw_step.c reads and changes it. Only the library's own files see it, and the tests that
 * look at the moments.
 */

#ifndef ADAMW_STATE_H
#define ADAMW_STATE_H

#include <stdint.h>
#include "../include/adamw.h"

/**
 * The state of one block of parameters between its steps. It owns both moments.
 */
struct adamw_state {

  /**
   * The number of parameters in the block.
   *
   * @var int parameter_count.
   */
  int parameter_count;

  /**
   * The settings, which were checked when the state was created.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;

  /**
   * The number of steps so far.
   *
   * @var int64_t step_count.
   */
  int64_t step_count;

  /**
   * The first moment of every parameter: the moving average of its gradient.
   *
   * @var double *first_moment.
   */
  double *first_moment;

  /**
   * The second moment of every parameter: the moving average of its squared
   * gradient.
   *
   * @var double *second_moment.
   */
  double *second_moment;
};

#endif // ADAMW_STATE_H
