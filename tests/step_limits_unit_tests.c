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
 * @file step_limits_unit_tests.c
 * @brief The unit tests of adamw_step() at both sides of its limits.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <num.h>
#include <test.h>
#include "../include/adamw.h"
#include "step_limits_unit_tests.h"
#include "test_model.h"

/**
 * The number of parameters of a longer block. It is a prime number, so no block of numbers that
 * the processor takes at once fits into it.
 */
#define LONG_BLOCK_SIZE 19

/**
 * How many steps show what happens in a long run. The correction of the second moment
 * is 1 in all its digits after about 37,000.
 */
#define LONG_RUN 40000

/**
 * One value of a parameter or of a gradient, and what a step with it says.
 */
struct value_case {

  /**
   * What the value is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The value.
   *
   * @var double value.
   */
  double value;

  /**
   * The answer.
   *
   * @var enum adamw_status expected.
   */
  enum adamw_status expected;
};

/**
 * Create an optimizer that has taken one step already, so that no moment in it is 0. The model has
 * its first parameters again after it.
 *
 * @param struct test_model *model
 *   The model.
 *
 * @return struct adamw*
 *   The optimizer, which adamw_destroy() frees. NULL when there is none, and a failed check says
 *   so.
 */
static struct adamw* create_stepped_optimizer(struct test_model *model) {
  fill_model(model);
  const struct adamw_settings settings = usual_settings();
  struct adamw *adamw = create_optimizer(model->blocks, MODEL_BLOCKS, &settings);
  enum adamw_status status = adamw_step(adamw, NULL);
  if (status != ADAMW_OK) {
    (void)unit_test_report("adamw_step()", "takes a first step for the test", false); // The caller counts it: it gets none.
    adamw_destroy(&adamw);
  }
  fill_model(model);
  return adamw;
}

/**
 * Tell whether an error names one value.
 *
 * @param const struct adamw_error *error
 *   The error.
 * @param size_t place
 *   The place of the value among all values of the model.
 * @param bool is_in_gradient
 *   Whether it is a value of the gradient.
 * @param double value
 *   The value.
 *
 * @return bool
 *   true when it does, otherwise false.
 */
static bool is_error_right(const struct adamw_error *error, size_t place, bool is_in_gradient, double value) {
  bool is_place_right = (error->block == place / BLOCK_VALUES && error->place == place % BLOCK_VALUES);
  bool is_value_right = unit_test_is_same_number(error->value, value);
  return is_place_right && is_value_right && error->is_in_gradient == is_in_gradient;
}

/**
 * Tell whether an error names no value.
 *
 * @param const struct adamw_error *error
 *   The error.
 *
 * @return bool
 *   true when its places are SIZE_MAX and its value is NaN; otherwise false.
 */
static bool is_error_empty(const struct adamw_error *error) {
  return error->block == SIZE_MAX && error->place == SIZE_MAX && isnan(error->value);
}

/**
 * Check a step that has to be refused: it says which value it was, and changes no parameter and
 * nothing of the optimizer. The next step goes on as if the refused one had never been there.
 *
 * @param const char *name
 *   What is wrong with the step.
 * @param size_t place
 *   The place of the value among all values of the model.
 * @param bool is_in_gradient
 *   Whether it is a value of the gradient.
 * @param const struct value_case *value_case
 *   The value.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_step(const char *name, size_t place, bool is_in_gradient, const struct value_case *value_case) {
  struct test_model model;
  struct test_model untouched_model;
  struct adamw *adamw = create_stepped_optimizer(&model);
  struct adamw *untouched_adamw = create_stepped_optimizer(&untouched_model);
  double *values = is_in_gradient ? model.gradient : model.values;
  double right_value = values[place];
  values[place] = value_case->value;
  struct adamw_error error = {.block = 99, .place = 99, .is_in_gradient = !is_in_gradient, .value = 99.0};
  enum adamw_status status = adamw_step(adamw, &error);
  bool is_right = is_error_right(&error, place, is_in_gradient, value_case->value);
  values[place] = right_value;
  const struct model_moments moments = read_moments(adamw);
  const struct model_moments untouched_moments = read_moments(untouched_adamw);
  bool are_moments_kept = are_same_moments(&moments, &untouched_moments);
  bool are_values_kept = unit_test_are_same_numbers(model.values, untouched_model.values, MODEL_VALUES);
  size_t failures = unit_test_report(name, "the step is refused, and says which value it was", status == value_case->expected && is_right);
  failures += unit_test_report(name, "neither the parameters nor the optimizer changed", are_moments_kept && are_values_kept);
  status = adamw_step(adamw, NULL);
  enum adamw_status untouched_status = adamw_step(untouched_adamw, NULL);
  adamw_destroy(&adamw);
  adamw_destroy(&untouched_adamw);
  bool is_same_step = unit_test_are_same_numbers(model.values, untouched_model.values, MODEL_VALUES);
  return failures + unit_test_report(name, "the next step goes on as if the refused one had never been there", status == ADAMW_OK && untouched_status == ADAMW_OK && is_same_step);
}

/**
 * Check a step that has to be taken: every number after it is finite.
 *
 * @param const char *name
 *   What is special in the step.
 * @param size_t place
 *   The place of the value among all values of the model.
 * @param bool is_in_gradient
 *   Whether it is a value of the gradient.
 * @param const struct value_case *value_case
 *   The value.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_accepted_step(const char *name, size_t place, bool is_in_gradient, const struct value_case *value_case) {
  struct test_model model;
  struct adamw *adamw = create_stepped_optimizer(&model);
  double *values = is_in_gradient ? model.gradient : model.values;
  values[place] = value_case->value;
  struct adamw_error error = {.block = 99, .place = 99, .is_in_gradient = true, .value = 99.0};
  enum adamw_status status = adamw_step(adamw, &error);
  const struct model_moments moments = read_moments(adamw);
  adamw_destroy(&adamw);
  bool are_moments_finite = num_are_finite(moments.first, MODEL_VALUES) && num_are_finite(moments.second, MODEL_VALUES);
  bool are_values_finite = num_are_finite(model.values, MODEL_VALUES);
  size_t failures = unit_test_report(name, "every number after the step is finite", are_moments_finite && are_values_finite);
  bool is_empty = is_error_empty(&error);
  return failures + unit_test_report(name, "the step is taken, and names no value", status == ADAMW_OK && moments.step_count == 2 && is_empty);
}

/**
 * Check values at each place of a model.
 *
 * @param const struct value_case *cases
 *   The values.
 * @param size_t case_count
 *   How many there are.
 * @param bool is_in_gradient
 *   Whether they are values of the gradient, or parameters.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_values(const struct value_case *cases, size_t case_count, bool is_in_gradient) {
  size_t failures = 0;
  for (size_t i = 0; i < case_count * MODEL_VALUES; i++) {
    const struct value_case *value_case = &cases[i / MODEL_VALUES];
    size_t place = i % MODEL_VALUES;
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%s %zu is %s", is_in_gradient ? "gradient" : "parameter", place, value_case->name); // The room fits every name.
    bool is_accepted = (value_case->expected == ADAMW_OK);
    failures += is_accepted ? check_accepted_step(name, place, is_in_gradient, value_case) : check_refused_step(name, place, is_in_gradient, value_case);
  }
  return failures;
}

/**
 * Check which gradients and which parameters a step takes: each limit, and the first number behind
 * it.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_limits(void) {
  double above_largest = nextafter(ADAMW_LARGEST_GRADIENT, INFINITY);
  const struct value_case gradients[] = {
    {"the largest one", ADAMW_LARGEST_GRADIENT, ADAMW_OK},
    {"the largest one below 0", -ADAMW_LARGEST_GRADIENT, ADAMW_OK},
    {"the smallest one", DBL_TRUE_MIN, ADAMW_OK},
    {"the first one above the largest", above_largest, ADAMW_TOO_LARGE},
    {"the first one behind the largest below 0", -above_largest, ADAMW_TOO_LARGE},
    {"infinite", INFINITY, ADAMW_NOT_FINITE},
    {"minus infinity", -INFINITY, ADAMW_NOT_FINITE},
    {"not a number", NAN, ADAMW_NOT_FINITE},
  };
  static const struct value_case parameters[] = {
    {"the largest double", DBL_MAX, ADAMW_OK},
    {"the largest double below 0", -DBL_MAX, ADAMW_OK},
    {"infinite", INFINITY, ADAMW_NOT_FINITE},
    {"minus infinity", -INFINITY, ADAMW_NOT_FINITE},
    {"not a number", NAN, ADAMW_NOT_FINITE},
  };
  size_t failures = check_values(gradients, sizeof(gradients) / sizeof(gradients[0]), true);
  return failures + check_values(parameters, sizeof(parameters) / sizeof(parameters[0]), false);
}

/**
 * Check what a step says about two wrong values, and without an optimizer.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_errors(void) {
  struct test_model model;
  struct adamw *adamw = create_stepped_optimizer(&model);
  model.values[1] = INFINITY;
  model.gradient[2] = NAN;
  struct adamw_error error = {.block = 99, .place = 99, .is_in_gradient = true, .value = 99.0};
  enum adamw_status status = adamw_step(adamw, &error);
  bool is_right = is_error_right(&error, 1, false, INFINITY);
  size_t failures = unit_test_report("two wrong values", "the step names the one in the first block", status == ADAMW_NOT_FINITE && is_right);
  adamw_destroy(&adamw);
  status = adamw_step(NULL, &error);
  bool is_empty = is_error_empty(&error);
  failures += unit_test_report("adamw_step()", "refuses to work without an optimizer, and names no value", status == ADAMW_BAD_ARGUMENT && is_empty);
  status = adamw_step(NULL, NULL);
  return failures + unit_test_report("adamw_step()", "refuses to work without an optimizer and a place for the error", status == ADAMW_BAD_ARGUMENT);
}

/**
 * Check a block whose length no vector of the processor divides: a wrong number at its last place
 * is seen, in the parameters and in the gradient.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_long_block(void) {
  struct unit_test_tolerance tolerance = unit_test_within(1e-14);
  const struct adamw_settings settings = usual_settings();
  double parameters[LONG_BLOCK_SIZE];
  double gradient[LONG_BLOCK_SIZE];
  double expected[LONG_BLOCK_SIZE];
  for (size_t i = 0; i < LONG_BLOCK_SIZE; i++) {
    parameters[i] = 1.0;
    gradient[i] = 0.5;

    // 1 less the decay of 0.001, and less a step of 0.1 * 0.5 / (0.5 + 1e-8).
    expected[i] = 0.899000002;
  }
  const struct parameter_block block = make_block("a long block", parameters, gradient, LONG_BLOCK_SIZE);
  struct adamw *adamw = create_optimizer(&block, 1, &settings);
  struct adamw_error error;
  gradient[LONG_BLOCK_SIZE - 1] = INFINITY;
  enum adamw_status status = adamw_step(adamw, &error);
  size_t failures = unit_test_report("a block of 19 parameters", "refuses an infinite last value of the gradient", status == ADAMW_NOT_FINITE && error.place == LONG_BLOCK_SIZE - 1);
  gradient[LONG_BLOCK_SIZE - 1] = 0.5;
  parameters[LONG_BLOCK_SIZE - 1] = NAN;
  status = adamw_step(adamw, &error);
  failures += unit_test_report("a block of 19 parameters", "refuses a last parameter that is not a number", status == ADAMW_NOT_FINITE && error.place == LONG_BLOCK_SIZE - 1);
  parameters[LONG_BLOCK_SIZE - 1] = 1.0;
  status = adamw_step(adamw, NULL);
  adamw_destroy(&adamw);
  failures += unit_test_report("a block of 19 parameters", "takes a step that is right", status == ADAMW_OK);
  return failures + unit_test_close_array("a block of 19 parameters after its first step", tolerance, parameters, expected, LONG_BLOCK_SIZE);
}

/**
 * Check a long run at every limit at once: the largest learning rate, the largest parameters, and
 * the largest gradients, which push away from 0, to 0, and to and fro.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_long_run(void) {
  struct adamw_settings settings = adamw_default_settings();
  settings.learning_rate = ADAMW_LARGEST_LEARNING_RATE;
  settings.weight_decay = 0.0;
  struct test_model model;
  fill_model(&model);
  static const double values[MODEL_VALUES] = {DBL_MAX, DBL_MAX, -DBL_MAX, -DBL_MAX};
  static const double gradient[MODEL_VALUES] = {-ADAMW_LARGEST_GRADIENT, ADAMW_LARGEST_GRADIENT, ADAMW_LARGEST_GRADIENT, -ADAMW_LARGEST_GRADIENT};
  num_copy(values, model.values, MODEL_VALUES);
  num_copy(gradient, model.gradient, MODEL_VALUES);
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  size_t taken_count = 0;
  for (size_t i = 0; i < LONG_RUN; i++) {
    enum adamw_status status = adamw_step(adamw, NULL);
    taken_count += (status == ADAMW_OK) ? 1 : 0;
    model.gradient[2] = -model.gradient[2];
  }
  const struct model_moments moments = read_moments(adamw);
  adamw_destroy(&adamw);
  bool are_moments_finite = num_are_finite(moments.first, MODEL_VALUES) && num_are_finite(moments.second, MODEL_VALUES);
  bool are_values_finite = num_are_finite(model.values, MODEL_VALUES);
  size_t failures = unit_test_report("adamw_step()", "takes every step of a long run at the limits", taken_count == LONG_RUN && are_moments_finite);
  return failures + unit_test_report("adamw_step()", "leaves every parameter finite behind this run", are_values_finite);
}

/**
 * Check how far a step can move a parameter: 7.2703 times the learning rate.
 *
 * The gradients are those that reach it. Each one is beta2 / beta1 times the one before it, up to
 * the largest one at the last step.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_largest_move(void) {
  struct unit_test_tolerance tolerance = unit_test_within(1e-4);
  struct adamw_settings settings = adamw_default_settings();
  settings.learning_rate = 1.0;
  settings.weight_decay = 0.0;
  double parameter = 0.0;
  double gradient = 0.0;
  const struct parameter_block block = make_block("one parameter", &parameter, &gradient, 1);
  struct adamw *adamw = create_optimizer(&block, 1, &settings);
  double largest_move = 0.0;
  size_t taken_count = 0;
  for (size_t i = 1; i <= LONG_RUN; i++) {
    double shrinking = pow(settings.beta1 / settings.beta2, (double)(LONG_RUN - i));
    gradient = ADAMW_LARGEST_GRADIENT * shrinking;
    parameter = 0.0;
    enum adamw_status status = adamw_step(adamw, NULL);
    taken_count += (status == ADAMW_OK) ? 1 : 0;
    double move = fabs(parameter);
    largest_move = fmax(largest_move, move);
  }
  adamw_destroy(&adamw);
  size_t failures = unit_test_report("adamw_step()", "takes every step to the largest move", taken_count == LONG_RUN);
  return failures + unit_test_close_value("the largest move for a learning rate of 1", tolerance, largest_move, 7.2703);
}

/** {@inheritdoc} */
size_t run_step_limits_unit_tests(void) {
  size_t failures = check_limits();
  failures += check_errors();
  failures += check_long_block();
  failures += check_long_run();
  failures += check_largest_move();
  return failures;
}
