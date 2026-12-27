/**
 * @file limits_unit_tests.c
 * @brief The unit tests at both ends of every limit: of the settings, and of a step.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <test.h>
#include "../src/adamw_state.h"
#include "limits_unit_tests.h"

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
 * Two settings, and whether they are accepted.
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
   * 1 when adamw_state_create() has to give a state, otherwise 0.
   *
   * @var int is_accepted.
   */
  int is_accepted;
};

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
  return is_same_first_moment && is_same_second_moment && first->step_count == second->step_count;
}

/**
 * Create a state that has taken one step already, so that nothing in it is 0.
 *
 * @return struct adamw_state*
 *   The state, or NULL when that failed.
 */
static struct adamw_state *create_stepped_state(void) {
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
 * Check which settings adamw_state_create() takes: each limit, and the first number
 * behind it.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_settings(void) {
  const double above_largest_rate = nextafter(ADAMW_LARGEST_LEARNING_RATE, INFINITY);
  const double below_one = nextafter(1.0, 0.0);
  const struct settings_case cases[] = {
    {"it takes the smallest learning rate", {DBL_TRUE_MIN, 0.0}, 1},
    {"it takes the largest learning rate", {ADAMW_LARGEST_LEARNING_RATE, 0.0}, 1},
    {"it refuses the first learning rate above the largest", {above_largest_rate, 0.0}, 0},
    {"it takes a product of the first number below 1", {1.0, below_one}, 1},
    {"it refuses a product of exactly 1", {1.0, 1.0}, 0},
    {"it refuses a product of exactly 1 from other factors", {0.5, 2.0}, 0},
    {"it refuses a product above 1", {1.0, 3.0}, 0},
    {"it refuses a product that is infinite", {ADAMW_LARGEST_LEARNING_RATE, DBL_MAX}, 0},
    {"it takes a large weight decay with a small learning rate", {1e-10, 1e9}, 1},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct adamw_state *state = adamw_state_create(1, &cases[i].settings);
    const int is_accepted = (state != NULL);
    adamw_state_destroy(state);
    failure_count += unit_test_report("adamw_state_create()", is_accepted == cases[i].is_accepted, cases[i].name);
  }
  const struct adamw_state *refused = adamw_state_create(1, NULL);
  failure_count += unit_test_report("adamw_state_create()", refused == NULL, "it refuses to work without settings");
  return failure_count;
}

/**
 * Check that a state keeps a copy of its settings.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_settings_are_copied(void) {
  struct adamw_settings settings = usual_settings;
  struct adamw_state *state = adamw_state_create(BLOCK_SIZE, &settings);
  settings.learning_rate = 0.5;
  settings.weight_decay = 0.5;
  struct adamw_state *expected_state = adamw_state_create(BLOCK_SIZE, &usual_settings);
  struct block block = usual_block;
  struct block expected_block = usual_block;
  const int status = adamw_step(state, block.parameters, block.gradient);
  const int expected_status = adamw_step(expected_state, expected_block.parameters, expected_block.gradient);
  adamw_state_destroy(state);
  adamw_state_destroy(expected_state);
  int failure_count = unit_test_report("adamw_step()", status == 0 && expected_status == 0, "it takes a step after the caller's settings changed");
  failure_count += unit_test_identical("a state keeps its settings when the caller's change", block.parameters, expected_block.parameters, BLOCK_SIZE);
  return failure_count;
}

/**
 * Check a step that has to be refused: it changes nothing, and the next one goes on as
 * if it had never been there.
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
  struct adamw_state *expected_state = create_stepped_state();
  if (state == NULL || expected_state == NULL) {
    adamw_state_destroy(state);
    adamw_state_destroy(expected_state);
    return unit_test_report(name, 0, "the test has its states");
  }
  struct block block = *refused_block;
  const int status = adamw_step(state, block.parameters, block.gradient);
  const int is_same_parameters = are_same_numbers(block.parameters, refused_block->parameters);
  const int is_same_state = are_same_states(state, expected_state);
  int failure_count = unit_test_report(name, status == 1, "the step is refused");
  failure_count += unit_test_report(name, is_same_parameters && is_same_state, "neither the parameters nor the state changed");

  struct block next_block = usual_block;
  struct block expected_block = usual_block;
  const int next_status = adamw_step(state, next_block.parameters, next_block.gradient);
  const int expected_status = adamw_step(expected_state, expected_block.parameters, expected_block.gradient);
  const int is_same_step = are_same_numbers(next_block.parameters, expected_block.parameters);
  failure_count += unit_test_report(name, next_status == 0 && expected_status == 0 && is_same_step, "the next step goes on as if it had never been there");
  adamw_state_destroy(state);
  adamw_state_destroy(expected_state);
  return failure_count;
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
  const int status = adamw_step(state, block.parameters, block.gradient);
  int is_finite_result = are_finite(block.parameters);
  is_finite_result = is_finite_result && are_finite(state->first_moment);
  is_finite_result = is_finite_result && are_finite(state->second_moment);
  adamw_state_destroy(state);
  return unit_test_report(name, status == 0 && is_finite_result, "the step is taken, and every number is finite");
}

/**
 * Check a value at each place of a block, as a parameter or in the gradient.
 *
 * @param const struct value_case *value_case
 *   The value.
 * @param int is_gradient
 *   1 for a value of the gradient, 0 for a parameter.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_value(const struct value_case *value_case, int is_gradient) {
  const char *kind = (is_gradient == 1) ? "gradient" : "parameter";
  int failure_count = 0;
  for (size_t i = 0; i < BLOCK_SIZE; i++) {
    struct block block = usual_block;
    double *values = (is_gradient == 1) ? block.gradient : block.parameters;
    values[i] = value_case->value;
    char name[NAME_SIZE];
    snprintf(name, sizeof(name), "%s %zu is %s", kind, i, value_case->name);
    failure_count += (value_case->is_accepted == 1) ? check_accepted_step(name, &block) : check_refused_step(name, &block);
  }
  return failure_count;
}

/**
 * Check which gradients and which parameters a step takes: each limit, and the first
 * number behind it.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_values(void) {
  const double above_largest = nextafter(ADAMW_LARGEST_GRADIENT, INFINITY);
  const struct value_case gradients[] = {
    {"the largest one", ADAMW_LARGEST_GRADIENT, 1},
    {"the largest one below 0", -ADAMW_LARGEST_GRADIENT, 1},
    {"the smallest one", DBL_TRUE_MIN, 1},
    {"the first one above the largest", above_largest, 0},
    {"the first one behind the largest below 0", -above_largest, 0},
    {"infinite", INFINITY, 0},
    {"minus infinity", -INFINITY, 0},
    {"not a number", NAN, 0},
  };
  const struct value_case parameters[] = {
    {"the largest double", DBL_MAX, 1},
    {"the largest double below 0", -DBL_MAX, 1},
    {"infinite", INFINITY, 0},
    {"minus infinity", -INFINITY, 0},
    {"not a number", NAN, 0},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(gradients) / sizeof(gradients[0]); i++) {
    failure_count += check_value(&gradients[i], 1);
  }
  for (size_t i = 0; i < sizeof(parameters) / sizeof(parameters[0]); i++) {
    failure_count += check_value(&parameters[i], 0);
  }
  return failure_count;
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
    const int status = adamw_step(state, parameters, gradient);
    taken_count += (status == 0) ? 1 : 0;
    gradient[2] = -gradient[2];
  }
  const int is_finite_result = are_finite(state->first_moment) && are_finite(state->second_moment);
  adamw_state_destroy(state);
  return unit_test_report("adamw_step()", taken_count == LONG_RUN && is_finite_result, "it takes every step of a long run at the limits");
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
  double parameter = 0.0;
  double move = 0.0;
  int refused_count = 0;
  for (int i = 1; i <= LONG_RUN; i++) {
    const double shrinking = pow(ADAMW_BETA1 / ADAMW_BETA2, LONG_RUN - i);
    const double gradient = ADAMW_LARGEST_GRADIENT * shrinking;
    parameter = 0.0;
    refused_count += adamw_step(state, &parameter, &gradient);
    const double size_of_move = fabs(parameter);
    move = fmax(move, size_of_move);
  }
  adamw_state_destroy(state);
  int failure_count = unit_test_report("adamw_step()", refused_count == 0, "it takes every step to the largest move");
  failure_count += unit_test_value("the largest move for a learning rate of 1", move, 7.2703, 1e-4);
  return failure_count;
}

/**
 * Check parameters and a gradient that lie in the same memory: each step gives the
 * same bits as with two arrays.
 *
 * @param const char *name
 *   How they lie.
 * @param size_t parameter_place
 *   Where the parameters start.
 * @param size_t gradient_place
 *   Where the gradient starts.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_shared_memory(const char *name, size_t parameter_place, size_t gradient_place) {
  double memory[BLOCK_SIZE + 1] = {1.0, -2.0, 0.5, 3.0};
  double *parameters = memory + parameter_place;
  const double *gradient = memory + gradient_place;
  struct adamw_state *state = create_stepped_state();
  struct adamw_state *expected_state = create_stepped_state();
  if (state == NULL || expected_state == NULL) {
    adamw_state_destroy(state);
    adamw_state_destroy(expected_state);
    return unit_test_report(name, 0, "the test has its states");
  }
  struct block expected = usual_block;
  memcpy(expected.parameters, parameters, sizeof(expected.parameters));
  memcpy(expected.gradient, gradient, sizeof(expected.gradient));
  const int status = adamw_step(state, parameters, gradient);
  const int expected_status = adamw_step(expected_state, expected.parameters, expected.gradient);
  const int is_same_state = are_same_states(state, expected_state);
  adamw_state_destroy(state);
  adamw_state_destroy(expected_state);
  int failure_count = unit_test_report(name, status == 0 && expected_status == 0 && is_same_state, "the state is as with two arrays");
  failure_count += unit_test_identical(name, parameters, expected.parameters, BLOCK_SIZE);
  return failure_count;
}

/**
 * Check that a block of one parameter works, and gives what the first one of a larger
 * block gives.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_one_parameter(void) {
  struct adamw_state *state = adamw_state_create(1, &usual_settings);
  struct adamw_state *expected_state = adamw_state_create(BLOCK_SIZE, &usual_settings);
  struct block block = usual_block;
  struct block expected_block = usual_block;
  const int status = adamw_step(state, block.parameters, block.gradient);
  const int expected_status = adamw_step(expected_state, expected_block.parameters, expected_block.gradient);
  adamw_state_destroy(state);
  adamw_state_destroy(expected_state);
  int failure_count = unit_test_report("adamw_step()", status == 0 && expected_status == 0, "it steps a block of one parameter");
  failure_count += unit_test_identical("a block of one parameter", block.parameters, expected_block.parameters, 1);
  failure_count += unit_test_identical("what follows a block of one parameter", block.parameters + 1, usual_block.parameters + 1, BLOCK_SIZE - 1);
  return failure_count;
}

/** {@inheritdoc} */
int run_limits_unit_tests(void) {
  int failure_count = check_settings();
  failure_count += check_settings_are_copied();
  failure_count += check_values();
  failure_count += check_long_run();
  failure_count += check_largest_move();
  failure_count += check_shared_memory("one array for the parameters and the gradient", 0, 0);
  failure_count += check_shared_memory("a gradient that starts before the parameters", 1, 0);
  failure_count += check_shared_memory("a gradient that starts behind the parameters", 0, 1);
  failure_count += check_one_parameter();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
