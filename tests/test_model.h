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
 * @file test_model.h
 * @brief A small model for the tests, and what its optimizer knows.
 */

#ifndef TEST_MODEL_H
#define TEST_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <parameter.h>
#include "../include/adamw.h"

/**
 * The blocks of the model, the values of each one, and of all together.
 */
#define MODEL_BLOCKS 2
#define BLOCK_VALUES 2
#define MODEL_VALUES (MODEL_BLOCKS * BLOCK_VALUES)

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 256

/**
 * A model with two blocks of two parameters. The weight decay is for the first block only.
 */
struct test_model {

  /**
   * The parameters, block after block.
   *
   * @var double values[MODEL_VALUES].
   */
  double values[MODEL_VALUES];

  /**
   * Their gradient.
   *
   * @var double gradient[MODEL_VALUES].
   */
  double gradient[MODEL_VALUES];

  /**
   * The list of the blocks.
   *
   * @var struct parameter_block blocks[MODEL_BLOCKS].
   */
  struct parameter_block blocks[MODEL_BLOCKS];
};

/**
 * What an optimizer of the model knows.
 */
struct model_moments {

  /**
   * The first moments.
   *
   * @var double first[MODEL_VALUES].
   */
  double first[MODEL_VALUES];

  /**
   * The second moments.
   *
   * @var double second[MODEL_VALUES].
   */
  double second[MODEL_VALUES];

  /**
   * The number of steps; SIZE_MAX when it couldn't be read.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * The settings.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;
};

/**
 * Give a block of a list.
 *
 * @param const char *name
 *   Its name.
 * @param double *values
 *   Its parameters, which only the optimizer changes.
 * @param double *gradient
 *   Their gradient, which nothing changes.
 * @param size_t count
 *   How many there are.
 *
 * @return struct parameter_block
 *   The block. The weight decay is for it.
 */
struct parameter_block make_block(const char *name, double *values, double *gradient, size_t count);

/**
 * Fill a model with the parameters 1, -2, 0.5 and 3 and the gradient 0.5, 2, -0.25 and -1.
 *
 * @param struct test_model *model
 *   The model, which has to stay at its place: its list points into it.
 */
void fill_model(struct test_model *model);

/**
 * Give the settings of most tests: a learning rate of 0.1, a weight decay of 0.01, and the rest as
 * adamw_default_settings() has it.
 *
 * @return struct adamw_settings
 *   The settings.
 */
struct adamw_settings usual_settings(void);

/**
 * Create an optimizer for a test.
 *
 * @param const struct parameter_block *blocks
 *   The list.
 * @param size_t block_count
 *   The number of its blocks.
 * @param const struct adamw_settings *settings
 *   The settings.
 *
 * @return struct adamw*
 *   The optimizer, which adamw_destroy() frees. NULL when there is none, and a failed check says
 *   so.
 */
struct adamw* create_optimizer(const struct parameter_block *blocks, size_t block_count, const struct adamw_settings *settings);

/**
 * Read what an optimizer of the model knows.
 *
 * @param const struct adamw *adamw
 *   The optimizer.
 *
 * @return struct model_moments
 *   What it knows.
 */
struct model_moments read_moments(const struct adamw *adamw);

/**
 * Tell whether two optimizers know the same, bit for bit.
 *
 * @param const struct model_moments *first
 *   What one of them knows.
 * @param const struct model_moments *second
 *   What the other one knows.
 *
 * @return bool
 *   true when they do, otherwise false.
 */
bool are_same_moments(const struct model_moments *first, const struct model_moments *second);

#endif // TEST_MODEL_H
