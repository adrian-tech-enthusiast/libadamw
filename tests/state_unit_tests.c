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
 * @file state_unit_tests.c
 * @brief The unit tests of adamw_state_create() and adamw_state_destroy().
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../src/adamw_state.h"
#include "state_unit_tests.h"

/**
 * One call of adamw_state_create(), and whether it is accepted.
 */
struct create_case {

  /**
   * What the case is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number of parameters.
   *
   * @var int parameter_count.
   */
  int parameter_count;

  /**
   * The settings.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;

  /**
   * 1 when the call has to give a state, otherwise 0.
   *
   * @var int is_accepted.
   */
  int is_accepted;
};

/**
 * Check which calls adamw_state_create() accepts: each limit, and the first number
 * behind it.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_limits(void) {
  double above_largest_rate = nextafter(ADAMW_LARGEST_LEARNING_RATE, INFINITY);
  double below_one = nextafter(1.0, 0.0);
  const struct create_case cases[] = {
    {"it takes one parameter", 1, {0.1, 0.01}, 1},
    {"it refuses 0 parameters", 0, {0.1, 0.01}, 0},
    {"it refuses a negative number of parameters", INT_MIN, {0.1, 0.01}, 0},
    {"it takes the smallest learning rate", 2, {DBL_TRUE_MIN, 0.01}, 1},
    {"it takes the largest learning rate", 2, {ADAMW_LARGEST_LEARNING_RATE, 0.0}, 1},
    {"it refuses the first learning rate above the largest", 2, {above_largest_rate, 0.0}, 0},
    {"it refuses a learning rate of 0", 2, {0.0, 0.01}, 0},
    {"it refuses the first learning rate below 0", 2, {-DBL_TRUE_MIN, 0.01}, 0},
    {"it refuses an infinite learning rate", 2, {INFINITY, 0.0}, 0},
    {"it refuses a learning rate of minus infinity", 2, {-INFINITY, 0.0}, 0},
    {"it refuses a learning rate that is not a number", 2, {NAN, 0.0}, 0},
    {"it takes a weight decay of 0", 2, {0.1, 0.0}, 1},
    {"it refuses the first weight decay below 0", 2, {0.1, -DBL_TRUE_MIN}, 0},
    {"it refuses an infinite weight decay", 2, {0.1, INFINITY}, 0},
    {"it refuses a weight decay of minus infinity", 2, {0.1, -INFINITY}, 0},
    {"it refuses a weight decay that is not a number", 2, {0.1, NAN}, 0},
    {"it takes a product of the first number below 1", 2, {1.0, below_one}, 1},
    {"it refuses a product of exactly 1", 2, {1.0, 1.0}, 0},
    {"it refuses a product of exactly 1 from other factors", 2, {0.5, 2.0}, 0},
    {"it refuses a product above 1", 2, {1.0, 3.0}, 0},
    {"it refuses a product that is infinite", 2, {ADAMW_LARGEST_LEARNING_RATE, DBL_MAX}, 0},
    {"it takes a large weight decay with a small learning rate", 2, {1e-10, 1e9}, 1},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct adamw_state *state = adamw_state_create(cases[i].parameter_count, &cases[i].settings);
    int is_accepted = (state != NULL);
    adamw_state_destroy(state);
    failures += unit_test_report("adamw_state_create()", is_accepted == cases[i].is_accepted, cases[i].name);
  }
  return failures;
}

/**
 * Check the calls with a NULL pointer.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_null(void) {
  const struct adamw_state *state = adamw_state_create(2, NULL);
  int failures = unit_test_report("adamw_state_create()", state == NULL, "it refuses to work without settings");

  // It has to come back from this call. There is nothing else to see.
  adamw_state_destroy(NULL);
  return failures;
}

/**
 * Check what a new state holds: moments of 0, no steps, and a copy of the settings.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_new_state(void) {
  struct adamw_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01};
  struct adamw_state *state = adamw_state_create(3, &settings);
  if (state == NULL) {
    return unit_test_report("adamw_state_create()", 0, "it gives a new state");
  }
  settings.learning_rate = 0.5;
  settings.weight_decay = 0.5;
  const double zeros[] = {0.0, 0.0, 0.0};
  int failures = unit_test_identical("the first moment of a new state", state->first_moment, zeros, 3);
  failures += unit_test_identical("the second moment of a new state", state->second_moment, zeros, 3);
  failures += unit_test_report("a new state", state->step_count == 0, "it has taken no step");
  failures += unit_test_value("the learning rate, when the caller's changed", state->settings.learning_rate, 0.1, 0.0);
  failures += unit_test_value("the weight decay, when the caller's changed", state->settings.weight_decay, 0.01, 0.0);
  adamw_state_destroy(state);
  return failures;
}

/** {@inheritdoc} */
int run_state_unit_tests(void) {
  int failures = check_limits();
  failures += check_null();
  failures += check_new_state();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
