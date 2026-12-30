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
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <num.h>
#include <test.h>
#include "../src/adamw_state.h"
#include "step_limits_unit_tests.h"

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 256

/**
 * The number of parameters in a block here: a first one, a middle one and a last one.
 */
#define BLOCK_SIZE 3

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
 * Settings that every step here can take.
 */
static const struct adamw_settings usual_settings = {.learning_rate = 0.1, .weight_decay = 0.01};

/**
 * One value of a parameter or of a gradient, and whether it is accepted.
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
   * 1 when adamw_step() has to take it, otherwise 0.
   *
   * @var int is_accepted.
   */
  int is_accepted;
};

/**
 * A block of parameters with the gradient of its next step.
 */
struct block {

  /**
   * The parameters.
   *
   * @var double parameters[BLOCK_SIZE].
   */
  double parameters[BLOCK_SIZE];

  /**
   * The gradient.
   *
   * @var double gradient[BLOCK_SIZE].
   */
  double gradient[BLOCK_SIZE];
};

/**
 * A block that every state here can step.
 */
static const struct block usual_block = {.parameters = {1.0, -2.0, 0.5}, .gradient = {0.5, 2.0, -0.25}};

/**
 * Tell whether two states hold the same numbers, bit for bit.
 *
 * @param const struct adamw_state *first
 *   A state of BLOCK_SIZE parameters.
 * @param const struct adamw_state *second
 *   The other one.
 *
 * @return int
 *   1 when they do, otherwise 0.
 */
static int are_same_states(const struct adamw_state *first, const struct adamw_state *second) {
  int is_same_first_moment = unit_test_are_same_numbers(first->first_moment, second->first_moment, BLOCK_SIZE);
  int is_same_second_moment = unit_test_are_same_numbers(first->second_moment, second->second_moment, BLOCK_SIZE);
  return is_same_first_moment != 0 && is_same_second_moment != 0 && first->step_count == second->step_count;
}

/**
 * Create a state that has taken one step already, so that nothing in it is 0.
 *
 * @return struct adamw_state*
 *   The state, or NULL when that failed.
 */
static struct adamw_state* create_stepped_state(void) {
  struct adamw_state *state = adamw_state_create(BLOCK_SIZE, &usual_settings);
  if (state == NULL) {
    return NULL;
  }
  struct block block = usual_block;
  if (adamw_step(state, block.parameters, block.gradient) != 0) {
    adamw_state_destroy(state);
    return NULL;
  }
  return state;
}

/**
 * Check that a step is refused, and changes neither the parameters nor the state.
 *
 * @param const char *name
 *   What is wrong with the step.
 * @param struct adamw_state *state
 *   The state.
 * @param const struct adamw_state *untouched_state
 *   Another state, which went the same way so far.
 * @param const struct block *refused_block
 *   The block of the step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refusal(const char *name, struct adamw_state *state, const struct adamw_state *untouched_state, const struct block *refused_block) {
  struct block block = *refused_block;
  int can_step = adamw_can_step(state, block.parameters, block.gradient);
  int status = adamw_step(state, block.parameters, block.gradient);
  int is_same_block = unit_test_are_same_numbers(block.parameters, refused_block->parameters, BLOCK_SIZE);
  int is_same_state = are_same_states(state, untouched_state);
  int failures = unit_test_report(name, status == 1, "the step is refused");
  failures += unit_test_report(name, can_step == 0, "adamw_can_step() says so before");
  failures += unit_test_report(name, is_same_block != 0 && is_same_state != 0, "neither the parameters nor the state changed");
  return failures;
}

/**
 * Check that two states take the same next step.
 *
 * @param const char *name
 *   What was wrong with the step that the one state refused.
 * @param struct adamw_state *state
 *   That state.
 * @param struct adamw_state *untouched_state
 *   The other one, which never saw it.
 *
 * @return int
 *   0 when the check passed, otherwise 1.
 */
static int check_next_step(const char *name, struct adamw_state *state, struct adamw_state *untouched_state) {
  struct block block = usual_block;
  struct block expected_block = usual_block;
  int status = adamw_step(state, block.parameters, block.gradient);
  status += adamw_step(untouched_state, expected_block.parameters, expected_block.gradient);
  int is_same_step = unit_test_are_same_numbers(block.parameters, expected_block.parameters, BLOCK_SIZE);
  return unit_test_report(name, status == 0 && is_same_step != 0, "the next step goes on as if the refused one had never been there");
}

/**
 * Check a step that has to be refused, and the one after it.
 *
 * @param const char *name
 *   What is wrong with the step.
 * @param const struct block *refused_block
 *   The block of the step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_step(const char *name, const struct block *refused_block) {
  struct adamw_state *state = create_stepped_state();
  struct adamw_state *untouched_state = create_stepped_state();
  int failures = 0;
  if (state == NULL || untouched_state == NULL) {
    failures = unit_test_report(name, 0, "the test has its states");
  } else {
    failures = check_refusal(name, state, untouched_state, refused_block);
    failures += check_next_step(name, state, untouched_state);
  }
  adamw_state_destroy(state);
  adamw_state_destroy(untouched_state);
  return failures;
}

/**
 * Check a step that has to be taken: every number after it is finite.
 *
 * @param const char *name
 *   What is special in the step.
 * @param const struct block *accepted_block
 *   The block of the step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_accepted_step(const char *name, const struct block *accepted_block) {
  struct adamw_state *state = create_stepped_state();
  if (state == NULL) {
    return unit_test_report(name, 0, "the test has its state");
  }
  struct block block = *accepted_block;
  int can_step = adamw_can_step(state, block.parameters, block.gradient);
  int status = adamw_step(state, block.parameters, block.gradient);
  int is_finite_result = num_are_finite(block.parameters, BLOCK_SIZE);
  is_finite_result = is_finite_result != 0 && num_are_finite(state->first_moment, BLOCK_SIZE);
  is_finite_result = is_finite_result != 0 && num_are_finite(state->second_moment, BLOCK_SIZE);
  adamw_state_destroy(state);
  int failures = unit_test_report(name, status == 0 && is_finite_result != 0, "the step is taken, and every number is finite");
  return failures + unit_test_report(name, can_step != 0, "adamw_can_step() says so before");
}

/**
 * Check a value at each place of the gradient.
 *
 * @param const struct value_case *value_case
 *   The value.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_gradient(const struct value_case *value_case) {
  int failures = 0;
  for (size_t i = 0; i < BLOCK_SIZE; i++) {
    struct block block = usual_block;
    block.gradient[i] = value_case->value;
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "gradient %zu is %s", i, value_case->name); // The room fits every name.
    failures += (value_case->is_accepted != 0) ? check_accepted_step(name, &block) : check_refused_step(name, &block);
  }
  return failures;
}

/**
 * Check a value at each place of the parameters.
 *
 * @param const struct value_case *value_case
 *   The value.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_parameter(const struct value_case *value_case) {
  int failures = 0;
  for (size_t i = 0; i < BLOCK_SIZE; i++) {
    struct block block = usual_block;
    block.parameters[i] = value_case->value;
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "parameter %zu is %s", i, value_case->name); // The room fits every name.
    failures += (value_case->is_accepted != 0) ? check_accepted_step(name, &block) : check_refused_step(name, &block);
  }
  return failures;
}

/**
 * Check which gradients a step takes: each limit, and the first number behind it.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_gradients(void) {
  double above_largest = nextafter(ADAMW_LARGEST_GRADIENT, INFINITY);
  const struct value_case cases[] = {
    {"the largest one", ADAMW_LARGEST_GRADIENT, 1},
    {"the largest one below 0", -ADAMW_LARGEST_GRADIENT, 1},
    {"the smallest one", DBL_TRUE_MIN, 1},
    {"the first one above the largest", above_largest, 0},
    {"the first one behind the largest below 0", -above_largest, 0},
    {"infinite", INFINITY, 0},
    {"minus infinity", -INFINITY, 0},
    {"not a number", NAN, 0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_gradient(&cases[i]);
  }
  return failures;
}

/**
 * Check which parameters a step takes: every one that is finite.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_parameters(void) {
  static const struct value_case cases[] = {
    {"the largest double", DBL_MAX, 1},
    {"the largest double below 0", -DBL_MAX, 1},
    {"infinite", INFINITY, 0},
    {"minus infinity", -INFINITY, 0},
    {"not a number", NAN, 0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_parameter(&cases[i]);
  }
  return failures;
}

/**
 * Check that the question alone changes nothing: a state that was asked takes the same step as
 * one that wasn't.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_question(void) {
  const char *name = "adamw_can_step()";
  struct adamw_state *state = create_stepped_state();
  struct adamw_state *untouched_state = create_stepped_state();
  int failures = 0;
  if (state == NULL || untouched_state == NULL) {
    failures = unit_test_report(name, 0, "the test has its states");
  } else {
    struct block block = usual_block;
    int can_step = adamw_can_step(state, block.parameters, block.gradient);
    int is_same_state = are_same_states(state, untouched_state);
    failures = unit_test_report(name, can_step != 0, "it allows a step that is right");
    failures += unit_test_report(name, is_same_state, "it doesn't change the state");
    failures += unit_test_identical("adamw_can_step(): the parameters stay", block.parameters, usual_block.parameters, BLOCK_SIZE);
    failures += unit_test_identical("adamw_can_step(): the gradient stays", block.gradient, usual_block.gradient, BLOCK_SIZE);
  }
  adamw_state_destroy(state);
  adamw_state_destroy(untouched_state);
  return failures;
}

/**
 * Check a block whose length no vector of the processor divides: a wrong number at its last place
 * is seen, in the parameters and in the gradient.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_long_block(void) {
  struct adamw_state *state = adamw_state_create(LONG_BLOCK_SIZE, &usual_settings);
  double parameters[LONG_BLOCK_SIZE];
  double gradient[LONG_BLOCK_SIZE];
  for (int i = 0; i < LONG_BLOCK_SIZE; i++) {
    parameters[i] = 1.0;
    gradient[i] = 0.5;
  }
  gradient[LONG_BLOCK_SIZE - 1] = INFINITY;
  int status = adamw_step(state, parameters, gradient);
  int failures = unit_test_report("a block of 19 parameters", status == 1, "it refuses an infinite last value of the gradient");
  gradient[LONG_BLOCK_SIZE - 1] = 0.5;
  parameters[LONG_BLOCK_SIZE - 1] = NAN;
  status = adamw_step(state, parameters, gradient);
  failures += unit_test_report("a block of 19 parameters", status == 1, "it refuses a last parameter that is not a number");
  parameters[LONG_BLOCK_SIZE - 1] = 1.0;
  status = adamw_step(state, parameters, gradient);
  adamw_state_destroy(state);

  // 1 less the decay of 0.001, and less a step of 0.1 * 0.5 / (0.5 + 1e-8).
  double expected[LONG_BLOCK_SIZE];
  for (int i = 0; i < LONG_BLOCK_SIZE; i++) {
    expected[i] = 0.899000002;
  }
  failures += unit_test_report("a block of 19 parameters", status == 0, "it takes a step that is right");
  return failures + unit_test_array("a block of 19 parameters after its first step", parameters, expected, LONG_BLOCK_SIZE, 1e-14);
}

/**
 * Check a long run at every limit at once: the largest learning rate, the largest
 * parameters, and the largest gradients, which push away from 0, to 0, and to and fro.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_long_run(void) {
  const struct adamw_settings settings = {.learning_rate = ADAMW_LARGEST_LEARNING_RATE, .weight_decay = 0.0};
  struct adamw_state *state = adamw_state_create(BLOCK_SIZE, &settings);
  if (state == NULL) {
    return unit_test_report("adamw_state_create()", 0, "it gives a state for a long run");
  }
  double parameters[BLOCK_SIZE] = {DBL_MAX, DBL_MAX, -DBL_MAX};
  double gradient[BLOCK_SIZE] = {-ADAMW_LARGEST_GRADIENT, ADAMW_LARGEST_GRADIENT, ADAMW_LARGEST_GRADIENT};
  int taken_count = 0;
  for (int i = 0; i < LONG_RUN; i++) {
    int status = adamw_step(state, parameters, gradient);
    taken_count += (status == 0) ? 1 : 0;
    gradient[2] = -gradient[2];
  }
  int is_finite_state = num_are_finite(state->first_moment, BLOCK_SIZE) && num_are_finite(state->second_moment, BLOCK_SIZE);
  int are_finite_parameters = num_are_finite(parameters, BLOCK_SIZE);
  adamw_state_destroy(state);
  int failures = unit_test_report("adamw_step()", taken_count == LONG_RUN && is_finite_state != 0, "it takes every step of a long run at the limits");
  return failures + unit_test_report("adamw_step()", are_finite_parameters, "every parameter is finite behind this run");
}

/**
 * Check how far a step can move a parameter: 7.2703 times the learning rate.
 *
 * The gradients are those that reach it. Each one is beta2 / beta1 times the one before
 * it, up to the largest one at the last step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_largest_move(void) {
  const struct adamw_settings settings = {.learning_rate = 1.0, .weight_decay = 0.0};
  struct adamw_state *state = adamw_state_create(1, &settings);
  if (state == NULL) {
    return unit_test_report("adamw_state_create()", 0, "it gives a state for the largest move");
  }
  double largest_move = 0.0;
  int refused_count = 0;
  for (int i = 1; i <= LONG_RUN; i++) {
    double shrinking = pow(ADAMW_BETA1 / ADAMW_BETA2, LONG_RUN - i);
    double gradient = ADAMW_LARGEST_GRADIENT * shrinking;
    double parameter = 0.0;
    refused_count += adamw_step(state, &parameter, &gradient);
    double move = fabs(parameter);
    largest_move = fmax(largest_move, move);
  }
  adamw_state_destroy(state);
  int failures = unit_test_report("adamw_step()", refused_count == 0, "it takes every step to the largest move");
  failures += unit_test_value("the largest move for a learning rate of 1", largest_move, 7.2703, 1e-4);
  return failures;
}

/** {@inheritdoc} */
int run_step_limits_unit_tests(void) {
  int failures = check_gradients();
  failures += check_parameters();
  failures += check_question();
  failures += check_long_block();
  failures += check_long_run();
  failures += check_largest_move();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
