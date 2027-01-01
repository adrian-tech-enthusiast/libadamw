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
 * @file settings_unit_tests.c
 * @brief The unit tests of the settings: adamw_default_settings(), adamw_check_settings() and
 *   adamw_set_learning_rate().
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/adamw.h"
#include "settings_unit_tests.h"
#include "test_model.h"

/**
 * Settings, and what adamw_check_settings() has to say about them.
 */
struct settings_case {

  /**
   * What the case is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The settings.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;

  /**
   * The answer.
   *
   * @var enum adamw_status expected.
   */
  enum adamw_status expected;
};

/**
 * Check each limit of the settings, and the first number behind it.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_limits(void) {
  double above_largest_rate = nextafter(ADAMW_LARGEST_LEARNING_RATE, INFINITY);
  double below_smallest_epsilon = nextafter(ADAMW_SMALLEST_EPSILON, 0.0);
  double below_one = nextafter(1.0, 0.0);
  const struct settings_case cases[] = {
    {"a learning rate of 0 is taken", {0.0, 0.01, 0.9, 0.999, 1e-8}, ADAMW_OK},
    {"the smallest learning rate is taken", {DBL_TRUE_MIN, 0.01, 0.9, 0.999, 1e-8}, ADAMW_OK},
    {"the largest learning rate is taken", {ADAMW_LARGEST_LEARNING_RATE, 0.0, 0.9, 0.999, 1e-8}, ADAMW_OK},
    {"the first learning rate above the largest is refused", {above_largest_rate, 0.0, 0.9, 0.999, 1e-8}, ADAMW_BAD_LEARNING_RATE},
    {"the first learning rate below 0 is refused", {-DBL_TRUE_MIN, 0.01, 0.9, 0.999, 1e-8}, ADAMW_BAD_LEARNING_RATE},
    {"an infinite learning rate is refused", {INFINITY, 0.0, 0.9, 0.999, 1e-8}, ADAMW_BAD_LEARNING_RATE},
    {"a learning rate of minus infinity is refused", {-INFINITY, 0.0, 0.9, 0.999, 1e-8}, ADAMW_BAD_LEARNING_RATE},
    {"a learning rate that is not a number is refused", {NAN, 0.0, 0.9, 0.999, 1e-8}, ADAMW_BAD_LEARNING_RATE},
    {"a weight decay of 0 is taken", {0.1, 0.0, 0.9, 0.999, 1e-8}, ADAMW_OK},
    {"the first weight decay below 0 is refused", {0.1, -DBL_TRUE_MIN, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"an infinite weight decay is refused", {0.1, INFINITY, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"an infinite weight decay is refused beside a learning rate of 0", {0.0, INFINITY, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"a weight decay of minus infinity is refused", {0.1, -INFINITY, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"a weight decay that is not a number is refused", {0.1, NAN, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"a product of the first number below 1 is taken", {1.0, below_one, 0.9, 0.999, 1e-8}, ADAMW_OK},
    {"a product of exactly 1 is refused", {1.0, 1.0, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"a product of exactly 1 from other factors is refused", {0.5, 2.0, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"a product above 1 is refused", {1.0, 3.0, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"a product that is infinite is refused", {ADAMW_LARGEST_LEARNING_RATE, DBL_MAX, 0.9, 0.999, 1e-8}, ADAMW_BAD_WEIGHT_DECAY},
    {"a large weight decay with a small learning rate is taken", {1e-10, 1e9, 0.9, 0.999, 1e-8}, ADAMW_OK},
    {"betas of 0 are taken", {0.1, 0.01, 0.0, 0.0, 1e-8}, ADAMW_OK},
    {"betas of the first number below 1 are taken", {0.1, 0.01, below_one, below_one, 1e-8}, ADAMW_OK},
    {"a beta1 of 1 is refused", {0.1, 0.01, 1.0, 0.999, 1e-8}, ADAMW_BAD_BETA},
    {"a beta2 of 1 is refused", {0.1, 0.01, 0.9, 1.0, 1e-8}, ADAMW_BAD_BETA},
    {"the first beta1 below 0 is refused", {0.1, 0.01, -DBL_TRUE_MIN, 0.999, 1e-8}, ADAMW_BAD_BETA},
    {"the first beta2 below 0 is refused", {0.1, 0.01, 0.9, -DBL_TRUE_MIN, 1e-8}, ADAMW_BAD_BETA},
    {"a beta1 that is not a number is refused", {0.1, 0.01, NAN, 0.999, 1e-8}, ADAMW_BAD_BETA},
    {"a beta2 that is not a number is refused", {0.1, 0.01, 0.9, NAN, 1e-8}, ADAMW_BAD_BETA},
    {"the smallest epsilon is taken", {0.1, 0.01, 0.9, 0.999, ADAMW_SMALLEST_EPSILON}, ADAMW_OK},
    {"the largest epsilon is taken", {0.1, 0.01, 0.9, 0.999, DBL_MAX}, ADAMW_OK},
    {"the first epsilon below the smallest is refused", {0.1, 0.01, 0.9, 0.999, below_smallest_epsilon}, ADAMW_BAD_EPSILON},
    {"an infinite epsilon is refused", {0.1, 0.01, 0.9, 0.999, INFINITY}, ADAMW_BAD_EPSILON},
    {"an epsilon that is not a number is refused", {0.1, 0.01, 0.9, 0.999, NAN}, ADAMW_BAD_EPSILON},
    {"settings of nothing but zeros are refused", {0.0, 0.0, 0.0, 0.0, 0.0}, ADAMW_BAD_EPSILON},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    enum adamw_status status = adamw_check_settings(&cases[i].settings);
    failures += unit_test_report("adamw_check_settings()", status == cases[i].expected, cases[i].name);
  }
  enum adamw_status status = adamw_check_settings(NULL);
  return failures + unit_test_report("adamw_check_settings()", status == ADAMW_BAD_ARGUMENT, "missing settings are refused");
}

/**
 * Check the settings that a program begins with.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_default_settings(void) {
  struct adamw_settings settings = adamw_default_settings();
  const double values[] = {settings.learning_rate, settings.weight_decay, settings.beta1, settings.beta2, settings.epsilon};
  static const double expected[] = {0.001, 0.01, 0.9, 0.999, 1e-8};
  int failures = unit_test_identical("the learning rate, the weight decay, both betas and epsilon at the start", values, expected, 5);
  enum adamw_status status = adamw_check_settings(&settings);
  return failures + unit_test_report("adamw_default_settings()", status == ADAMW_OK, "gives settings that are taken");
}

/**
 * Check a learning rate that changes between two steps: the moments stay, and the next step has the
 * new one.
 *
 * With beta1 and beta2 of 0, a step moves a parameter by the learning rate, but for epsilon.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_new_learning_rate(void) {
  const struct adamw_settings settings = {.learning_rate = 0.5, .weight_decay = 0.0, .beta1 = 0.0, .beta2 = 0.0, .epsilon = 1e-20};
  struct test_model model;
  fill_model(&model);
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  enum adamw_status first_status = adamw_step(adamw, NULL);
  const struct model_moments before = read_moments(adamw);
  enum adamw_status status = adamw_set_learning_rate(adamw, 0.25);
  const struct model_moments after = read_moments(adamw);
  int failures = unit_test_report("adamw_set_learning_rate()", status == ADAMW_OK && after.settings.learning_rate == 0.25, "takes a new learning rate");
  bool are_moments_kept = are_same_moments(&before, &after);
  failures += unit_test_report("adamw_set_learning_rate()", are_moments_kept, "keeps the moments and the number of steps");
  status = adamw_step(adamw, NULL);
  adamw_destroy(&adamw);
  static const double expected[MODEL_VALUES] = {0.25, -2.75, 1.25, 3.75};
  failures += unit_test_report("adamw_step()", first_status == ADAMW_OK && status == ADAMW_OK, "takes a step with each learning rate");
  return failures + unit_test_identical("a step of 0.5 and one of 0.25", model.values, expected, MODEL_VALUES);
}

/**
 * Check the learning rates that an optimizer refuses, and that it keeps the old one then.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_learning_rates(void) {
  struct test_model model;
  fill_model(&model);
  const struct adamw_settings settings = usual_settings();
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  enum adamw_status status = adamw_set_learning_rate(adamw, -0.1);
  int failures = unit_test_report("adamw_set_learning_rate()", status == ADAMW_BAD_LEARNING_RATE, "refuses a negative learning rate");
  status = adamw_set_learning_rate(adamw, 100.0);
  failures += unit_test_report("adamw_set_learning_rate()", status == ADAMW_BAD_WEIGHT_DECAY, "refuses one whose product with the weight decay is 1");
  const struct model_moments moments = read_moments(adamw);
  failures += unit_test_report("adamw_set_learning_rate()", moments.settings.learning_rate == 0.1, "keeps the old one then");
  status = adamw_set_learning_rate(NULL, 0.1);
  adamw_destroy(&adamw);
  return failures + unit_test_report("adamw_set_learning_rate()", status == ADAMW_BAD_ARGUMENT, "refuses to work without an optimizer");
}

/** {@inheritdoc} */
int run_settings_unit_tests(void) {
  int failures = check_default_settings();
  failures += check_limits();
  failures += check_new_learning_rate();
  failures += check_refused_learning_rates();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
