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
 * @file step_unit_tests.c
 * @brief The unit tests of the numbers that adamw_step() gives.
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../src/adamw_state.h"
#include "adamw_reference.h"
#include "step_unit_tests.h"

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 128

/**
 * How far a number around 1 may be from the exact one after a few steps.
 */
#define TOLERANCE 1e-14

/**
 * How far a parameter may be from the reference after REFERENCE_STEPS steps, which round
 * in another order.
 */
#define REFERENCE_TOLERANCE 1e-12

/**
 * How many steps are compared with the reference.
 */
#define REFERENCE_STEPS 300

/**
 * The settings of every state here, unless a test needs others.
 */
static const struct adamw_settings usual_settings = {.learning_rate = 0.1, .weight_decay = 0.01};

/**
 * One step of a block of two parameters, and what it leaves.
 */
struct known_step {

  /**
   * The gradient.
   *
   * @var double gradient[2].
   */
  double gradient[2];

  /**
   * The parameters after the step.
   *
   * @var double parameters[2].
   */
  double parameters[2];

  /**
   * The first moments after the step.
   *
   * @var double first_moment[2].
   */
  double first_moment[2];

  /**
   * The second moments after the step.
   *
   * @var double second_moment[2].
   */
  double second_moment[2];
};

/**
 * Four steps that follow each other, from the parameters 1 and -2. They were calculated
 * with 60 decimal digits.
 */
static const struct known_step known_steps[] = {
  {{0.5, 2.0}, {0.899000002, -2.0979999995}, {0.05, 0.2}, {0.00025, 0.004}},
  {{-0.25, 1.0}, {0.8714672987058462, -2.1891199627919904}, {0.02, 0.28}, {0.00031225, 0.004996}},
  {{0.0, 0.0}, {0.8500079016867622, -2.2589885985256632}, {0.018, 0.252}, {0.00031193775, 0.004991004}},
  {{3.0, -4.0}, {0.7889406079326354, -2.234758348636319}, {0.3162, -0.1732}, {0.00931162581225, 0.020986012996}},
};

/**
 * Check the two numbers that a known step leaves in one array.
 *
 * @param const char *step_name
 *   Which step it is, for the line of the check.
 * @param const char *array_name
 *   Which array it is, for the line too.
 * @param const double *values
 *   The numbers.
 * @param const double *expected
 *   The right ones.
 *
 * @return int
 *   0 when they agree, otherwise 1.
 */
static int check_known_numbers(const char *step_name, const char *array_name, const double *values, const double *expected) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: %s", step_name, array_name); // The room fits every name.
  return unit_test_array(name, values, expected, 2, TOLERANCE);
}

/**
 * Check one known step.
 *
 * @param const char *name
 *   Which step it is, for the lines of the checks.
 * @param struct adamw_state *state
 *   The state, after the steps before this one.
 * @param double *parameters
 *   The parameters, after the steps before this one.
 * @param const struct known_step *step
 *   The step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_known_step(const char *name, struct adamw_state *state, double *parameters, const struct known_step *step) {
  int status = adamw_step(state, parameters, step->gradient);
  int failures = unit_test_report(name, status == 0, "it is taken");
  failures += check_known_numbers(name, "the parameters", parameters, step->parameters);
  failures += check_known_numbers(name, "the first moments", state->first_moment, step->first_moment);
  failures += check_known_numbers(name, "the second moments", state->second_moment, step->second_moment);
  return failures;
}

/**
 * Check every known step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_known_steps(void) {
  struct adamw_state *state = adamw_state_create(2, &usual_settings);
  if (state == NULL) {
    return unit_test_report("adamw_state_create()", 0, "it gives a state for the known steps");
  }
  double parameters[] = {1.0, -2.0};
  int failures = 0;
  for (size_t i = 0; i < sizeof(known_steps) / sizeof(known_steps[0]); i++) {
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "known step %zu", i + 1); // The room fits every name.
    failures += check_known_step(name, state, parameters, &known_steps[i]);
  }
  adamw_state_destroy(state);
  return failures;
}

/**
 * Write a gradient that changes its sign and its size from step to step, and has another
 * scale for each parameter: from far below epsilon to 100,000.
 *
 * @param int step
 *   The number of the step.
 * @param double *gradient_out
 *   Receives the gradient, REFERENCE_SIZE values.
 */
static void write_gradient(int step, double *gradient_out) {
  static const double scales[REFERENCE_SIZE] = {1e-10, 1e-5, 1.0, 30.0, 1e5};
  for (int i = 0; i < REFERENCE_SIZE; i++) {
    double angle = 1.7 * step + 2.3 * i;
    gradient_out[i] = scales[i] * sin(angle);
  }
}

/**
 * Check many steps against the reference.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_against_reference(void) {
  struct adamw_state *state = adamw_state_create(REFERENCE_SIZE, &usual_settings);
  struct adamw_reference reference = {.settings = usual_settings};
  double parameters[REFERENCE_SIZE] = {1.0, -2.0, 0.5, 10.0, 0.0};
  double expected[REFERENCE_SIZE] = {1.0, -2.0, 0.5, 10.0, 0.0};
  int refused_count = 0;
  for (int step = 1; step <= REFERENCE_STEPS; step++) {
    double gradient[REFERENCE_SIZE];
    write_gradient(step, gradient);
    refused_count += adamw_step(state, parameters, gradient);
    adamw_reference_step(&reference, expected, gradient);
  }
  adamw_state_destroy(state);
  int failures = unit_test_report("adamw_step()", refused_count == 0, "it takes every step of the reference");
  failures += unit_test_array("the parameters after 300 steps, as the reference has them", parameters, expected, REFERENCE_SIZE, REFERENCE_TOLERANCE);
  return failures;
}

/**
 * Check two steps without a gradient: only the weight decay moves the parameters, and
 * without a decay nothing does.
 *
 * @param const char *name
 *   What has to happen.
 * @param double weight_decay
 *   The weight decay.
 * @param const double *expected
 *   The two parameters afterwards, from 2 and -0.5.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_no_gradient(const char *name, double weight_decay, const double *expected) {
  const struct adamw_settings settings = {.learning_rate = 0.1, .weight_decay = weight_decay};
  struct adamw_state *state = adamw_state_create(2, &settings);
  double parameters[] = {2.0, -0.5};
  const double gradient[] = {0.0, 0.0};
  int status = adamw_step(state, parameters, gradient);
  status += adamw_step(state, parameters, gradient);
  adamw_state_destroy(state);
  int failures = unit_test_report(name, status == 0, "the steps are taken");
  failures += unit_test_array(name, parameters, expected, 2, (weight_decay == 0.0) ? 0.0 : TOLERANCE);
  return failures;
}

/**
 * Check the order of the last line of the algorithm: the decay shrinks the parameter first, and
 * the step of Adam is taken from the rest.
 *
 * The parameter is 2^53, the decay halves it, and the step is 0.5, because epsilon is lost beside
 * the large gradient. From 2^52, a double can take 0.5 away. From 2^53 it can't: the step would
 * get lost, and 2^52 would come out.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_order_of_decay(void) {
  const struct adamw_settings settings = {.learning_rate = 0.5, .weight_decay = 1.0};
  struct adamw_state *state = adamw_state_create(1, &settings);
  double parameter = 0x1p53;
  double gradient = 0x1p40;
  int status = adamw_step(state, &parameter, &gradient);
  adamw_state_destroy(state);
  int failures = unit_test_report("adamw_step()", status == 0, "it takes the step from 2^53");
  return failures + unit_test_value("the step is taken from the parameter that has decayed", parameter, 4503599627370495.5, 0.0);
}

/**
 * Check that a missing argument is refused.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_null(void) {
  struct adamw_state *state = adamw_state_create(2, &usual_settings);
  if (state == NULL) {
    return unit_test_report("adamw_state_create()", 0, "it gives a state for the refused steps");
  }
  double parameters[] = {1.0, -2.0};
  const double gradient[] = {0.5, 2.0};
  int status = adamw_step(NULL, parameters, gradient);
  int failures = unit_test_report("adamw_step()", status == 1, "it refuses to work without a state");
  status = adamw_step(state, NULL, gradient);
  failures += unit_test_report("adamw_step()", status == 1, "it refuses to work without parameters");
  status = adamw_step(state, parameters, NULL);
  failures += unit_test_report("adamw_step()", status == 1, "it refuses to work without a gradient");
  int can_step = adamw_can_step(NULL, parameters, gradient);
  failures += unit_test_report("adamw_can_step()", can_step == 0, "it says 0 without a state");
  can_step = adamw_can_step(state, NULL, gradient);
  failures += unit_test_report("adamw_can_step()", can_step == 0, "it says 0 without parameters");
  can_step = adamw_can_step(state, parameters, NULL);
  failures += unit_test_report("adamw_can_step()", can_step == 0, "it says 0 without a gradient");
  status = check_known_step("the first step after refused ones", state, parameters, &known_steps[0]);
  failures += unit_test_report("adamw_step()", status == 0, "the refused steps don't count: the next one is the first");
  adamw_state_destroy(state);
  return failures;
}

/**
 * Check that a block of one parameter works, and that the step ends there.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_one_parameter(void) {
  struct adamw_state *state = adamw_state_create(1, &usual_settings);
  double parameters[] = {1.0, -2.0};
  const double gradient[] = {0.5, 2.0};
  int status = adamw_step(state, parameters, gradient);
  adamw_state_destroy(state);
  const double expected[] = {known_steps[0].parameters[0], -2.0};
  int failures = unit_test_report("adamw_step()", status == 0, "it steps a block of one parameter");
  failures += unit_test_array("a block of one parameter, and the number behind it", parameters, expected, 2, TOLERANCE);
  return failures;
}

/**
 * Check parameters and a gradient that lie in the same memory: three steps give the same
 * bits as with two arrays.
 *
 * @param const char *name
 *   How they lie.
 * @param size_t parameter_place
 *   Where the two parameters start.
 * @param size_t gradient_place
 *   Where the gradient starts.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_shared_memory(const char *name, size_t parameter_place, size_t gradient_place) {
  double memory[] = {1.0, -2.0, 0.5};
  double *parameters = memory + parameter_place;
  const double *gradient = memory + gradient_place;
  double expected[] = {parameters[0], parameters[1]};
  struct adamw_state *state = adamw_state_create(2, &usual_settings);
  struct adamw_state *expected_state = adamw_state_create(2, &usual_settings);
  int status = 0;
  for (int step = 1; step <= 3; step++) {
    const double separate_gradient[] = {gradient[0], gradient[1]};
    status += adamw_step(state, parameters, gradient);
    status += adamw_step(expected_state, expected, separate_gradient);
  }
  adamw_state_destroy(state);
  adamw_state_destroy(expected_state);
  int failures = unit_test_report(name, status == 0, "the steps are taken");
  failures += unit_test_identical(name, parameters, expected, 2);
  return failures;
}

/** {@inheritdoc} */
int run_step_unit_tests(void) {
  static const double decayed[] = {1.996002, -0.4990005};
  static const double unchanged[] = {2.0, -0.5};
  int failures = check_known_steps();
  failures += check_against_reference();
  failures += check_no_gradient("only the weight decay moves a parameter without a gradient", 0.01, decayed);
  failures += check_no_gradient("nothing moves a parameter without a gradient and a decay", 0.0, unchanged);
  failures += check_order_of_decay();
  failures += check_null();
  failures += check_one_parameter();
  failures += check_shared_memory("one array for the parameters and the gradient", 0, 0);
  failures += check_shared_memory("a gradient that starts before the parameters", 1, 0);
  failures += check_shared_memory("a gradient that starts behind the parameters", 0, 1);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
