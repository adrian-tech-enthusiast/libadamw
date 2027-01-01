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
 * @file life_unit_tests.c
 * @brief The unit tests of adamw_create(), adamw_reset() and adamw_destroy().
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <test.h>
#include "../include/adamw.h"
#include "life_unit_tests.h"
#include "test_model.h"

/**
 * What is wrong with a list.
 */
enum list_mistake {

  /**
   * Nothing.
   */
  MISTAKE_NONE,

  /**
   * It has no blocks.
   */
  MISTAKE_NO_BLOCKS,

  /**
   * No block has a gradient.
   */
  MISTAKE_NO_GRADIENT,

  /**
   * Only the second block has none.
   */
  MISTAKE_ONE_WITHOUT_GRADIENT,

  /**
   * The gradient of the first block is its array of parameters.
   */
  MISTAKE_OWN_GRADIENT,

  /**
   * The gradient of the first block begins at the last parameter of the second one.
   */
  MISTAKE_GRADIENT_IN_PARAMETERS,

  /**
   * Both blocks have the same gradient.
   */
  MISTAKE_SAME_GRADIENT,

  /**
   * Both blocks have the same parameters.
   */
  MISTAKE_SAME_PARAMETERS,

  /**
   * Both blocks have the same name.
   */
  MISTAKE_SAME_NAME,

  /**
   * Together, the blocks have more values than any memory.
   */
  MISTAKE_TOO_MANY_VALUES,
};

/**
 * A list, and what adamw_create() has to say about it.
 */
struct list_case {

  /**
   * What the case is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What is wrong with the list.
   *
   * @var enum list_mistake mistake.
   */
  enum list_mistake mistake;

  /**
   * The answer.
   *
   * @var enum adamw_status expected.
   */
  enum adamw_status expected;
};

/**
 * Put a mistake into the list of a model.
 *
 * @param struct test_model *model
 *   The model.
 * @param enum list_mistake mistake
 *   The mistake.
 */
static void spoil_list(struct test_model *model, enum list_mistake mistake) {
  struct parameter_block *first = &model->blocks[0];
  struct parameter_block *second = &model->blocks[1];
  if (mistake == MISTAKE_NO_GRADIENT) {
    first->gradient = NULL;
  }
  if (mistake == MISTAKE_NO_GRADIENT || mistake == MISTAKE_ONE_WITHOUT_GRADIENT) {
    second->gradient = NULL;
  }
  if (mistake == MISTAKE_OWN_GRADIENT) {
    first->gradient = first->values;
  }
  if (mistake == MISTAKE_GRADIENT_IN_PARAMETERS) {
    first->gradient = &second->values[1];
  }
  if (mistake == MISTAKE_SAME_GRADIENT) {
    second->gradient = first->gradient;
  }
  if (mistake == MISTAKE_SAME_PARAMETERS) {
    second->values = first->values;
  }
  if (mistake == MISTAKE_SAME_NAME) {
    *second = make_block(first->name, second->values, second->gradient, second->count);
  }
  if (mistake == MISTAKE_TOO_MANY_VALUES) {
    first->count = SIZE_MAX / sizeof(double);
  }
}

/**
 * Check which lists adamw_create() takes. A refusal sets the pointer to NULL.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_lists(void) {
  static const struct list_case cases[] = {
    {"takes a list that is complete", MISTAKE_NONE, ADAMW_OK},
    {"refuses a list without blocks", MISTAKE_NO_BLOCKS, ADAMW_BAD_LIST},
    {"refuses a list without gradients", MISTAKE_NO_GRADIENT, ADAMW_BAD_LIST},
    {"refuses a list with a block that has no gradient", MISTAKE_ONE_WITHOUT_GRADIENT, ADAMW_BAD_LIST},
    {"refuses a gradient that is the array of the parameters", MISTAKE_OWN_GRADIENT, ADAMW_BAD_LIST},
    {"refuses a gradient that begins in the parameters of another block", MISTAKE_GRADIENT_IN_PARAMETERS, ADAMW_BAD_LIST},
    {"refuses two blocks with one gradient", MISTAKE_SAME_GRADIENT, ADAMW_BAD_LIST},
    {"refuses two blocks with the same parameters", MISTAKE_SAME_PARAMETERS, ADAMW_BAD_LIST},
    {"refuses two blocks with the same name", MISTAKE_SAME_NAME, ADAMW_BAD_LIST},
    {"refuses more values than any memory has", MISTAKE_TOO_MANY_VALUES, ADAMW_BAD_LIST},
  };
  const struct adamw_settings settings = usual_settings();
  struct test_model other_model;
  fill_model(&other_model);
  struct adamw *other = create_optimizer(other_model.blocks, MODEL_BLOCKS, &settings);
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct test_model model;
    fill_model(&model);
    spoil_list(&model, cases[i].mistake);
    struct adamw *adamw = other;
    size_t block_count = (cases[i].mistake == MISTAKE_NO_BLOCKS) ? 0 : MODEL_BLOCKS;
    enum adamw_status status = adamw_create(model.blocks, block_count, &settings, &adamw);
    bool is_pointer_right = (cases[i].expected == ADAMW_OK) ? (adamw != NULL && adamw != other) : (adamw == NULL);
    failures += unit_test_report("adamw_create()", status == cases[i].expected && is_pointer_right, cases[i].name);
    if (is_pointer_right) {
      adamw_destroy(&adamw);
    }
  }
  adamw_destroy(&other);
  return failures;
}

/**
 * Check the calls that miss something, or have wrong settings, and that nothing happens to an
 * optimizer that is gone.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_arguments(void) {
  struct test_model model;
  fill_model(&model);
  struct adamw_settings settings = usual_settings();
  struct adamw *other = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  struct adamw *adamw = other;
  enum adamw_status status = adamw_create(NULL, MODEL_BLOCKS, &settings, &adamw);
  int failures = unit_test_report("adamw_create()", status == ADAMW_BAD_ARGUMENT && adamw == NULL, "refuses a missing list");
  adamw = other;
  status = adamw_create(model.blocks, MODEL_BLOCKS, NULL, &adamw);
  failures += unit_test_report("adamw_create()", status == ADAMW_BAD_ARGUMENT && adamw == NULL, "refuses missing settings");
  status = adamw_create(model.blocks, MODEL_BLOCKS, &settings, NULL);
  failures += unit_test_report("adamw_create()", status == ADAMW_BAD_ARGUMENT, "refuses a missing place for the optimizer");
  adamw = other;
  settings.beta2 = 1.0;
  status = adamw_create(model.blocks, MODEL_BLOCKS, &settings, &adamw);
  failures += unit_test_report("adamw_create()", status == ADAMW_BAD_BETA && adamw == NULL, "says what is wrong with the settings");
  adamw_destroy(&other);
  failures += unit_test_report("adamw_destroy()", other == NULL, "sets the pointer to NULL");
  adamw_destroy(&other);
  adamw_destroy(NULL);
  return failures + unit_test_report("adamw_destroy()", other == NULL, "takes an optimizer that is gone, and no address");
}

/**
 * Check what a new optimizer knows, and that it has copies of the list and of the settings.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_new_optimizer(void) {
  struct test_model model;
  fill_model(&model);
  struct test_model expected_model;
  fill_model(&expected_model);
  struct adamw_settings settings = usual_settings();
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  struct adamw *expected_adamw = create_optimizer(expected_model.blocks, MODEL_BLOCKS, &settings);
  const struct model_moments moments = read_moments(adamw);
  static const double zeros[MODEL_VALUES] = {0.0};
  int failures = unit_test_identical("the first moments of a new optimizer", moments.first, zeros, MODEL_VALUES);
  failures += unit_test_identical("the second moments of a new optimizer", moments.second, zeros, MODEL_VALUES);
  failures += unit_test_report("a new optimizer", moments.step_count == 0, "has taken no step");
  settings.learning_rate = 0.5;
  model.blocks[0] = (struct parameter_block){.count = 0};
  model.blocks[1] = (struct parameter_block){.count = 0};
  enum adamw_status status = adamw_step(adamw, NULL);
  enum adamw_status expected_status = adamw_step(expected_adamw, NULL);
  adamw_destroy(&adamw);
  adamw_destroy(&expected_adamw);
  failures += unit_test_report("a new optimizer", status == ADAMW_OK && expected_status == ADAMW_OK, "steps without the list and the settings of the caller");
  return failures + unit_test_identical("the step without the list and the settings of the caller", model.values, expected_model.values, MODEL_VALUES);
}

/**
 * Check a new beginning: the next steps are those of a new optimizer.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_reset(void) {
  struct test_model model;
  fill_model(&model);
  struct test_model expected_model;
  fill_model(&expected_model);
  const struct adamw_settings settings = usual_settings();
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  struct adamw *expected_adamw = create_optimizer(expected_model.blocks, MODEL_BLOCKS, &settings);
  const struct model_moments expected_moments = read_moments(expected_adamw);
  enum adamw_status step_status = adamw_step(adamw, NULL);
  enum adamw_status status = adamw_reset(adamw);
  const struct model_moments moments = read_moments(adamw);
  bool are_moments_new = are_same_moments(&moments, &expected_moments);
  int failures = unit_test_report("adamw_reset()", step_status == ADAMW_OK && status == ADAMW_OK && are_moments_new, "leaves the moments and the number of steps of a new optimizer");
  failures += unit_test_report("adamw_reset()", moments.settings.learning_rate == 0.1, "keeps the settings");
  fill_model(&model);
  status = adamw_step(adamw, NULL);
  enum adamw_status expected_status = adamw_step(expected_adamw, NULL);
  failures += unit_test_report("adamw_reset()", status == ADAMW_OK && expected_status == ADAMW_OK, "can be followed by a step");
  failures += unit_test_identical("the first step after a new beginning", model.values, expected_model.values, MODEL_VALUES);
  status = adamw_reset(NULL);
  adamw_destroy(&adamw);
  adamw_destroy(&expected_adamw);
  return failures + unit_test_report("adamw_reset()", status == ADAMW_BAD_ARGUMENT, "refuses to work without an optimizer");
}

/** {@inheritdoc} */
int run_life_unit_tests(void) {
  int failures = check_lists();
  failures += check_arguments();
  failures += check_new_optimizer();
  failures += check_reset();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
