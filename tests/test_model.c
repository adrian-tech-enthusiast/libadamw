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
 * @file test_model.c
 * @brief A small model for the tests, and what its optimizer knows.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <num.h>
#include <test.h>
#include "test_model.h"

/** {@inheritdoc} */
struct parameter_block make_block(const char *name, double *values, double *gradient, size_t count) {
  struct parameter_block block = {.values = values, .gradient = gradient, .count = count, .takes_decay = true};
  (void)snprintf(block.name, sizeof(block.name), "%s", name); // The room is enough for each name.
  return block;
}

/** {@inheritdoc} */
void fill_model(struct test_model *model) {
  static const double values[MODEL_VALUES] = {1.0, -2.0, 0.5, 3.0};
  static const double gradient[MODEL_VALUES] = {0.5, 2.0, -0.25, -1.0};
  num_copy(values, model->values, MODEL_VALUES);
  num_copy(gradient, model->gradient, MODEL_VALUES);
  model->blocks[0] = make_block("weights", model->values, model->gradient, BLOCK_VALUES);
  model->blocks[1] = make_block("bias", &model->values[BLOCK_VALUES], &model->gradient[BLOCK_VALUES], BLOCK_VALUES);
  model->blocks[1].takes_decay = false;
}

/** {@inheritdoc} */
struct adamw_settings usual_settings(void) {
  struct adamw_settings settings = adamw_default_settings();
  settings.learning_rate = 0.1;
  settings.weight_decay = 0.01;
  return settings;
}

/** {@inheritdoc} */
struct adamw* create_optimizer(const struct parameter_block *blocks, size_t block_count, const struct adamw_settings *settings) {
  struct adamw *adamw = NULL;
  enum adamw_status status = adamw_create(blocks, block_count, settings, &adamw);
  if (status != ADAMW_OK) {
    (void)unit_test_report("adamw_create()", "gives an optimizer for the test", false); // The caller counts it: it gets none.
  }
  return adamw;
}

/** {@inheritdoc} */
struct model_moments read_moments(const struct adamw *adamw) {
  struct model_moments moments = {.first = {NAN}, .second = {NAN}, .step_count = SIZE_MAX};
  struct adamw_snapshot snapshot = {.first_moments = moments.first, .second_moments = moments.second, .value_count = MODEL_VALUES};
  enum adamw_status status = adamw_take_snapshot(adamw, &snapshot);
  if (status == ADAMW_OK) {
    moments.step_count = snapshot.step_count;
    moments.settings = snapshot.settings;
  }
  return moments;
}

/** {@inheritdoc} */
bool are_same_moments(const struct model_moments *first, const struct model_moments *second) {
  bool is_first_same = unit_test_are_same_numbers(first->first, second->first, MODEL_VALUES);
  bool is_second_same = unit_test_are_same_numbers(first->second, second->second, MODEL_VALUES);
  return is_first_same && is_second_same && first->step_count == second->step_count;
}
