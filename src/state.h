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
 * @file state.h
 * @brief What an optimizer keeps from one step to the next.
 */

#ifndef STATE_H
#define STATE_H

#include <stddef.h>
#include <parameter.h>
#include "../include/adamw.h"

/**
 * The optimizer of one model. It owns its arrays, and the arrays in the blocks belong to the model.
 */
struct adamw {

  /**
   * A copy of the list of the parameters, which was checked at the start.
   *
   * @var struct parameter_block *blocks.
   */
  struct parameter_block *blocks;

  /**
   * How many blocks it has.
   *
   * @var size_t block_count.
   */
  size_t block_count;

  /**
   * How many values all blocks have together.
   *
   * @var size_t value_count.
   */
  size_t value_count;

  /**
   * The settings, which were checked.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;

  /**
   * How many steps there were.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * The first moment of each parameter, block after block: the moving average of its gradient.
   *
   * @var double *first_moments.
   */
  double *first_moments;

  /**
   * The second moment of each parameter, in the same order: the moving average of its squared
   * gradient.
   *
   * @var double *second_moments.
   */
  double *second_moments;
};

#endif // STATE_H
