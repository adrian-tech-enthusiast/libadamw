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
 * @file snapshot_unit_tests.c
 * @brief The unit tests of adamw_take_snapshot() and adamw_restore_snapshot().
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <test.h>
#include "../include/adamw.h"
#include "snapshot_unit_tests.h"
#include "test_model.h"

/**
 * How many steps come before the snapshot, and how many after it.
 */
#define STEPS 5

/**
 * The most steps that a snapshot may have.
 */
#define MOST_STEPS ((size_t)1 << 53)

/**
 * The room for the two arrays of a snapshot, which one mistake puts into each other.
 */
struct snapshot_arrays {

  /**
   * The first moments, and the second ones behind them.
   *
   * @var double values[2 * MODEL_VALUES].
   */
  double values[2 * MODEL_VALUES];
};

/**
 * Give a snapshot with its two arrays, whose numbers any optimizer of the model takes.
 *
 * @param struct snapshot_arrays *arrays
 *   The arrays.
 *
 * @return struct adamw_snapshot
 *   The snapshot, after 3 steps.
 */
static struct adamw_snapshot make_snapshot(struct snapshot_arrays *arrays) {
  static const double moments[2 * MODEL_VALUES] = {0.1, -0.2, 0.3, 0.0, 0.25, 0.5, 0.0, 1.0};
  for (size_t i = 0; i < 2 * MODEL_VALUES; i++) {
    arrays->values[i] = moments[i];
  }
  const struct adamw_settings settings = usual_settings();
  return (struct adamw_snapshot){.settings = settings, .step_count = 3, .first_moments = arrays->values, .second_moments = &arrays->values[MODEL_VALUES], .value_count = MODEL_VALUES};
}

/**
 * Take some steps, each with the gradient of the one before, doubled and turned around.
 *
 * @param struct adamw *adamw
 *   The optimizer.
 * @param struct test_model *model
 *   Its model.
 *
 * @return size_t
 *   How many steps were taken.
 */
static size_t take_steps(struct adamw *adamw, struct test_model *model) {
  size_t taken_count = 0;
  for (size_t step = 0; step < STEPS; step++) {
    enum adamw_status status = adamw_step(adamw, NULL);
    taken_count += (status == ADAMW_OK) ? 1 : 0;
    for (size_t i = 0; i < MODEL_VALUES; i++) {
      model->gradient[i] = -2.0 * model->gradient[i];
    }
  }
  return taken_count;
}

/**
 * Check a training that is stopped, and goes on with another optimizer: it ends with the same bits
 * as one that never stopped.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_training_that_goes_on(void) {
  const struct adamw_settings settings = {.learning_rate = 0.05, .weight_decay = 0.1, .beta1 = 0.8, .beta2 = 0.95, .epsilon = 1e-3};
  const struct adamw_settings default_settings = adamw_default_settings();
  struct test_model model;
  struct test_model expected_model;
  fill_model(&model);
  fill_model(&expected_model);
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  struct adamw *expected_adamw = create_optimizer(expected_model.blocks, MODEL_BLOCKS, &settings);
  size_t taken_count = take_steps(adamw, &model);
  taken_count += take_steps(expected_adamw, &expected_model);
  struct snapshot_arrays arrays;
  struct adamw_snapshot snapshot = make_snapshot(&arrays);
  enum adamw_status status = adamw_take_snapshot(adamw, &snapshot);
  size_t failures = unit_test_report("adamw_take_snapshot()", "takes a snapshot after 5 steps", status == ADAMW_OK && snapshot.step_count == STEPS);
  adamw_destroy(&adamw);
  adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &default_settings);
  status = adamw_restore_snapshot(adamw, &snapshot);
  failures += unit_test_report("adamw_restore_snapshot()", "puts it into another optimizer", status == ADAMW_OK);
  taken_count += take_steps(adamw, &model);
  taken_count += take_steps(expected_adamw, &expected_model);
  const struct model_moments moments = read_moments(adamw);
  const struct model_moments expected_moments = read_moments(expected_adamw);
  adamw_destroy(&adamw);
  adamw_destroy(&expected_adamw);
  bool are_moments_same = are_same_moments(&moments, &expected_moments);
  failures += unit_test_report("a training that goes on from a snapshot", "has the moments of one that never stopped", taken_count == (size_t)4 * STEPS && are_moments_same);
  return failures + unit_test_identical("the parameters of a training that goes on from a snapshot", model.values, expected_model.values, MODEL_VALUES);
}

/**
 * Check what a snapshot holds: the moments of each block at their places, and the settings.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_contents(void) {
  struct test_model model;
  fill_model(&model);
  const struct adamw_settings settings = {.learning_rate = 0.05, .weight_decay = 0.1, .beta1 = 0.75, .beta2 = 0.5, .epsilon = 1e-3};
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  enum adamw_status step_status = adamw_step(adamw, NULL);
  struct snapshot_arrays arrays;
  struct adamw_snapshot snapshot = make_snapshot(&arrays);
  enum adamw_status status = adamw_take_snapshot(adamw, &snapshot);
  adamw_destroy(&adamw);
  static const double expected[2 * MODEL_VALUES] = {0.125, 0.5, -0.0625, -0.25, 0.125, 2.0, 0.03125, 0.5};
  const double settings_values[] = {snapshot.settings.learning_rate, snapshot.settings.weight_decay, snapshot.settings.beta1, snapshot.settings.beta2, snapshot.settings.epsilon};
  static const double expected_settings[] = {0.05, 0.1, 0.75, 0.5, 1e-3};
  size_t failures = unit_test_report("a snapshot after one step", "has the number of steps", step_status == ADAMW_OK && status == ADAMW_OK && snapshot.step_count == 1);
  failures += unit_test_identical("the first and the second moments of a snapshot", arrays.values, expected, 2 * MODEL_VALUES);
  return failures + unit_test_identical("the settings of a snapshot", settings_values, expected_settings, 5);
}

/**
 * What is wrong with a call.
 */
enum call_mistake {

  /**
   * There is no optimizer.
   */
  MISTAKE_NO_OPTIMIZER,

  /**
   * There is no snapshot.
   */
  MISTAKE_NO_SNAPSHOT,

  /**
   * It has no array for the first moments.
   */
  MISTAKE_NO_FIRST,

  /**
   * It has no array for the second moments.
   */
  MISTAKE_NO_SECOND,

  /**
   * It has one value less than the optimizer.
   */
  MISTAKE_FEWER_VALUES,

  /**
   * It has one value more.
   */
  MISTAKE_MORE_VALUES,

  /**
   * Both arrays are the same.
   */
  MISTAKE_SAME_ARRAY,

  /**
   * The second array begins at the last value of the first one.
   */
  MISTAKE_SHARED_VALUE,
};

/**
 * A call, and the answer of both functions.
 */
struct call_case {

  /**
   * What the case is, for the lines of the checks.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What is wrong.
   *
   * @var enum call_mistake mistake.
   */
  enum call_mistake mistake;

  /**
   * The answer.
   *
   * @var enum adamw_status expected.
   */
  enum adamw_status expected;
};

/**
 * Put a mistake into a snapshot.
 *
 * @param struct adamw_snapshot *snapshot
 *   The snapshot.
 * @param enum call_mistake mistake
 *   The mistake. The first two aren't in the snapshot.
 */
static void spoil_snapshot(struct adamw_snapshot *snapshot, enum call_mistake mistake) {
  if (mistake == MISTAKE_NO_FIRST) {
    snapshot->first_moments = NULL;
  }
  if (mistake == MISTAKE_NO_SECOND) {
    snapshot->second_moments = NULL;
  }
  if (mistake == MISTAKE_FEWER_VALUES) {
    snapshot->value_count = MODEL_VALUES - 1;
  }
  if (mistake == MISTAKE_MORE_VALUES) {
    snapshot->value_count = MODEL_VALUES + 1;
  }
  if (mistake == MISTAKE_SAME_ARRAY) {
    snapshot->second_moments = snapshot->first_moments;
  }
  if (mistake == MISTAKE_SHARED_VALUE) {
    snapshot->second_moments = &snapshot->first_moments[MODEL_VALUES - 1];
  }
}

/**
 * Check one call that both functions refuse: nothing is written, neither into the snapshot nor into
 * the optimizer.
 *
 * @param const struct call_case *test
 *   The call.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_call(const struct call_case *test) {
  struct test_model model;
  fill_model(&model);
  const struct adamw_settings settings = adamw_default_settings();
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  enum adamw_status step_status = adamw_step(adamw, NULL);
  const struct model_moments before = read_moments(adamw);
  struct snapshot_arrays arrays;
  struct adamw_snapshot snapshot = make_snapshot(&arrays);
  const struct snapshot_arrays arrays_before = arrays;
  spoil_snapshot(&snapshot, test->mistake);
  struct adamw *used_adamw = (test->mistake == MISTAKE_NO_OPTIMIZER) ? NULL : adamw;
  struct adamw_snapshot *used_snapshot = (test->mistake == MISTAKE_NO_SNAPSHOT) ? NULL : &snapshot;
  enum adamw_status take_status = adamw_take_snapshot(used_adamw, used_snapshot);
  bool are_arrays_kept = unit_test_are_same_numbers(arrays.values, arrays_before.values, 2 * MODEL_VALUES);
  bool is_rest_kept = (snapshot.step_count == 3 && snapshot.settings.learning_rate == 0.1);
  size_t failures = unit_test_report("adamw_take_snapshot()", test->name, step_status == ADAMW_OK && take_status == test->expected);
  failures += unit_test_report(test->name, "the snapshot stays as it was", are_arrays_kept && is_rest_kept);
  enum adamw_status restore_status = adamw_restore_snapshot(used_adamw, used_snapshot);
  const struct model_moments after = read_moments(adamw);
  adamw_destroy(&adamw);
  bool is_optimizer_kept = are_same_moments(&before, &after) && after.settings.learning_rate == 0.001;
  failures += unit_test_report("adamw_restore_snapshot()", test->name, restore_status == test->expected);
  return failures + unit_test_report(test->name, "the optimizer stays as it was", is_optimizer_kept);
}

/**
 * Check the calls that both functions refuse.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_calls(void) {
  static const struct call_case cases[] = {
    {"refuses to work without an optimizer", MISTAKE_NO_OPTIMIZER, ADAMW_BAD_ARGUMENT},
    {"refuses to work without a snapshot", MISTAKE_NO_SNAPSHOT, ADAMW_BAD_ARGUMENT},
    {"refuses a snapshot without first moments", MISTAKE_NO_FIRST, ADAMW_BAD_ARGUMENT},
    {"refuses a snapshot without second moments", MISTAKE_NO_SECOND, ADAMW_BAD_ARGUMENT},
    {"refuses a snapshot with one value less", MISTAKE_FEWER_VALUES, ADAMW_WRONG_FORM},
    {"refuses a snapshot with one value more", MISTAKE_MORE_VALUES, ADAMW_WRONG_FORM},
    {"refuses one array for both moments", MISTAKE_SAME_ARRAY, ADAMW_BAD_ARGUMENT},
    {"refuses two arrays that share a value", MISTAKE_SHARED_VALUE, ADAMW_BAD_ARGUMENT},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_refused_call(&cases[i]);
  }
  return failures;
}

/**
 * Numbers of a snapshot, and what adamw_restore_snapshot() says about them.
 */
struct number_case {

  /**
   * What the case is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The last first moment.
   *
   * @var double first_moment.
   */
  double first_moment;

  /**
   * The last second moment.
   *
   * @var double second_moment.
   */
  double second_moment;

  /**
   * The number of steps.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * The answer.
   *
   * @var enum adamw_status expected.
   */
  enum adamw_status expected;
};

/**
 * Check one case. All other moments are 0.
 *
 * @param const struct number_case *test
 *   The case.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_numbers(const struct number_case *test) {
  struct test_model model;
  fill_model(&model);
  const struct adamw_settings settings = adamw_default_settings();
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  const struct model_moments before = read_moments(adamw);
  struct snapshot_arrays arrays = {.values = {0.0}};
  arrays.values[MODEL_VALUES - 1] = test->first_moment;
  arrays.values[(2 * MODEL_VALUES) - 1] = test->second_moment;
  const struct adamw_snapshot snapshot = {.settings = settings, .step_count = test->step_count, .first_moments = arrays.values, .second_moments = &arrays.values[MODEL_VALUES], .value_count = MODEL_VALUES};
  enum adamw_status status = adamw_restore_snapshot(adamw, &snapshot);
  const struct model_moments after = read_moments(adamw);
  adamw_destroy(&adamw);
  bool is_kept = are_same_moments(&before, &after);
  bool is_taken = (after.first[MODEL_VALUES - 1] == test->first_moment && after.second[MODEL_VALUES - 1] == test->second_moment && after.step_count == test->step_count);
  bool is_right = (test->expected == ADAMW_OK) ? is_taken : is_kept;
  return unit_test_report("adamw_restore_snapshot()", test->name, status == test->expected && is_right);
}

/**
 * Check which numbers a snapshot may have: each limit, and the first number behind it.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_all_numbers(void) {
  double largest_first = 2.0 * ADAMW_LARGEST_GRADIENT;
  double above_largest_first = nextafter(largest_first, INFINITY);
  const struct number_case cases[] = {
    {"takes no moments without a step", 0.0, 0.0, 0, ADAMW_OK},
    {"takes no moments after a step", 0.0, 0.0, 1, ADAMW_OK},
    {"takes moments after a step", -0.5, 0.25, 1, ADAMW_OK},
    {"refuses a first moment without a step", -0.5, 0.0, 0, ADAMW_WRONG_FORM},
    {"refuses a second moment without a step", 0.0, 0.25, 0, ADAMW_WRONG_FORM},
    {"takes the largest first moment", largest_first, 0.25, 1, ADAMW_OK},
    {"takes the largest first moment below 0", -largest_first, 0.25, 1, ADAMW_OK},
    {"refuses the first one above it", above_largest_first, 0.25, 1, ADAMW_WRONG_FORM},
    {"refuses the first one behind it below 0", -above_largest_first, 0.25, 1, ADAMW_WRONG_FORM},
    {"takes the largest second moment", 0.5, DBL_MAX, 1, ADAMW_OK},
    {"refuses the first second moment below 0", 0.5, -DBL_TRUE_MIN, 1, ADAMW_WRONG_FORM},
    {"refuses a first moment that is not a number", NAN, 0.25, 1, ADAMW_NOT_FINITE},
    {"refuses an infinite first moment", INFINITY, 0.25, 1, ADAMW_NOT_FINITE},
    {"refuses a second moment that is not a number", 0.5, NAN, 1, ADAMW_NOT_FINITE},
    {"refuses an infinite second moment", 0.5, INFINITY, 1, ADAMW_NOT_FINITE},
    {"takes 2^53 steps", 0.5, 0.25, MOST_STEPS, ADAMW_OK},
    {"refuses one step more", 0.5, 0.25, MOST_STEPS + 1, ADAMW_WRONG_FORM},
    {"refuses the largest number of steps", 0.5, 0.25, SIZE_MAX, ADAMW_WRONG_FORM},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_numbers(&cases[i]);
  }
  return failures;
}

/**
 * Check that the settings of a snapshot are looked at too.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_settings_of_snapshot(void) {
  struct test_model model;
  fill_model(&model);
  const struct adamw_settings settings = adamw_default_settings();
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  struct snapshot_arrays arrays;
  struct adamw_snapshot snapshot = make_snapshot(&arrays);
  snapshot.settings.beta1 = 1.0;
  enum adamw_status status = adamw_restore_snapshot(adamw, &snapshot);
  const struct model_moments moments = read_moments(adamw);
  adamw_destroy(&adamw);
  return unit_test_report("adamw_restore_snapshot()", "refuses wrong settings, and keeps its own", status == ADAMW_BAD_BETA && moments.step_count == 0 && moments.settings.beta1 == 0.9);
}

/**
 * Check the largest step that a snapshot allows: the largest first moment, almost nothing to divide
 * it by, the largest learning rate and the smallest epsilon. It pushes the largest parameters away
 * from 0, and they stay finite.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_largest_step(void) {
  double below_one = nextafter(1.0, 0.0);
  const struct adamw_settings settings = {.learning_rate = ADAMW_LARGEST_LEARNING_RATE, .weight_decay = 0.0, .beta1 = below_one, .beta2 = 0.0, .epsilon = ADAMW_SMALLEST_EPSILON};
  double largest_first = 2.0 * ADAMW_LARGEST_GRADIENT;
  struct test_model model;
  fill_model(&model);
  for (size_t i = 0; i < MODEL_VALUES; i++) {
    model.values[i] = DBL_MAX;
    model.gradient[i] = 0.0;
  }
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  struct snapshot_arrays arrays = {.values = {-largest_first, -largest_first, -largest_first, -largest_first}};
  const struct adamw_snapshot snapshot = {.settings = settings, .step_count = 1, .first_moments = arrays.values, .second_moments = &arrays.values[MODEL_VALUES], .value_count = MODEL_VALUES};
  enum adamw_status restore_status = adamw_restore_snapshot(adamw, &snapshot);
  enum adamw_status status = adamw_step(adamw, NULL);
  adamw_destroy(&adamw);
  static const double expected[MODEL_VALUES] = {DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX};
  size_t failures = unit_test_report("the largest step from a snapshot", "is taken", restore_status == ADAMW_OK && status == ADAMW_OK);
  return failures + unit_test_identical("the largest parameters after the largest step from a snapshot", model.values, expected, MODEL_VALUES);
}

/** {@inheritdoc} */
size_t run_snapshot_unit_tests(void) {
  size_t failures = check_contents();
  failures += check_training_that_goes_on();
  failures += check_refused_calls();
  failures += check_all_numbers();
  failures += check_settings_of_snapshot();
  failures += check_largest_step();
  return failures;
}
