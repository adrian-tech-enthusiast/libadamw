/**
 * @file step_limits_unit_tests.c
 * @brief The unit tests of adamw_step() at both sides of its limits.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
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
 * Tell whether every value is finite.
 *
 * @param const double *values
 *   The values, BLOCK_SIZE of them.
 *
 * @return int
 *   1 when it is so, otherwise 0.
 */
static int are_finite(const double *values) {
  for (size_t i = 0; i < BLOCK_SIZE; i++) {
    if (!isfinite(values[i])) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether two arrays hold the same numbers, bit for bit.
 *
 * @param const double *first
 *   The one array, of BLOCK_SIZE numbers.
 * @param const double *second
 *   The other array.
 *
 * @return int
 *   1 when they do, otherwise 0.
 */
static int are_same_numbers(const double *first, const double *second) {
  for (size_t i = 0; i < BLOCK_SIZE; i++) {
    if (!unit_test_is_same_number(first[i], second[i])) {
      return 0;
    }
  }
  return 1;
}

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
  int is_same_first_moment = are_same_numbers(first->first_moment, second->first_moment);
  int is_same_second_moment = are_same_numbers(first->second_moment, second->second_moment);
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
  int status = adamw_step(state, block.parameters, block.gradient);
  int is_same_block = are_same_numbers(block.parameters, refused_block->parameters);
  int is_same_state = are_same_states(state, untouched_state);
  int failures = unit_test_report(name, status == 1, "the step is refused");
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
  int is_same_step = are_same_numbers(block.parameters, expected_block.parameters);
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
  int status = adamw_step(state, block.parameters, block.gradient);
  int is_finite_result = are_finite(block.parameters);
  is_finite_result = is_finite_result != 0 && are_finite(state->first_moment);
  is_finite_result = is_finite_result != 0 && are_finite(state->second_moment);
  adamw_state_destroy(state);
  return unit_test_report(name, status == 0 && is_finite_result != 0, "the step is taken, and every number is finite");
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
  int is_finite_result = are_finite(state->first_moment) && are_finite(state->second_moment);
  adamw_state_destroy(state);
  return unit_test_report("adamw_step()", taken_count == LONG_RUN && is_finite_result != 0, "it takes every step of a long run at the limits");
}

/**
 * Check how far a step can move a parameter: 7.27 times the learning rate.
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
  failures += check_long_run();
  failures += check_largest_move();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
