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
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <test.h>
#include "../include/adamw.h"
#include "adamw_reference.h"
#include "step_unit_tests.h"
#include "test_model.h"

/**
 * The room for the name of a known step.
 */
#define STEP_NAME_SIZE 40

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
 * @return size_t
 *   0 when they agree, otherwise 1.
 */
static size_t check_known_numbers(const char *step_name, const char *array_name, const double *values, const double *expected) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: %s", step_name, array_name); // The room fits every name.
  return unit_test_close_array(name, tolerance, values, expected, 2);
}

/**
 * Check one known step of the first block of a model. The second block has no gradient and no
 * weight decay, so it stays as it was.
 *
 * @param const char *name
 *   Which step it is, for the lines of the checks.
 * @param struct adamw *adamw
 *   The optimizer, after the steps before this one.
 * @param struct test_model *model
 *   The model, after the steps before this one.
 * @param const struct known_step *step
 *   The step.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_known_step(const char *name, struct adamw *adamw, struct test_model *model, const struct known_step *step) {
  model->gradient[0] = step->gradient[0];
  model->gradient[1] = step->gradient[1];
  enum adamw_status status = adamw_step(adamw, NULL);
  const struct model_moments moments = read_moments(adamw);
  size_t failures = unit_test_report(name, "is taken", status == ADAMW_OK);
  failures += check_known_numbers(name, "the parameters", model->values, step->parameters);
  failures += check_known_numbers(name, "the first moments", moments.first, step->first_moment);
  failures += check_known_numbers(name, "the second moments", moments.second, step->second_moment);
  bool is_other_block_kept = (model->values[2] == 0.5 && model->values[3] == 3.0);
  return failures + unit_test_report(name, "leaves the block without a gradient as it was", is_other_block_kept);
}

/**
 * Check every known step.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_known_steps(void) {
  const struct adamw_settings settings = usual_settings();
  struct test_model model;
  fill_model(&model);
  model.gradient[2] = 0.0;
  model.gradient[3] = 0.0;
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(known_steps) / sizeof(known_steps[0]); i++) {
    char name[STEP_NAME_SIZE];
    (void)snprintf(name, sizeof(name), "known step %zu", i + 1); // The room fits every name.
    failures += check_known_step(name, adamw, &model, &known_steps[i]);
  }
  adamw_destroy(&adamw);
  return failures;
}

/**
 * Write a gradient that changes its sign and its size from step to step, and has another scale for
 * each parameter: from far below epsilon to 100,000.
 *
 * @param double step
 *   The number of the step. Another block takes other numbers.
 * @param double *gradient_out
 *   Receives the gradient, REFERENCE_SIZE values.
 */
static void write_gradient(double step, double *gradient_out) {
  static const double scales[REFERENCE_SIZE] = {1e-10, 1e-5, 1.0, 30.0, 1e5};
  for (size_t i = 0; i < REFERENCE_SIZE; i++) {
    double angle = 1.7 * step + 2.3 * (double)i;
    gradient_out[i] = scales[i] * sin(angle);
  }
}

/**
 * Check many steps of two blocks against the reference. The weight decay is for the first block
 * only.
 *
 * @param const char *name
 *   What is particular to the settings.
 * @param const struct adamw_settings *settings
 *   The settings.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_against_reference(const char *name, const struct adamw_settings *settings) {
  struct unit_test_tolerance tolerance = unit_test_within(REFERENCE_TOLERANCE);
  struct adamw_reference references[2] = {{.settings = *settings}, {.settings = *settings}};
  references[1].settings.weight_decay = 0.0;
  double values[2][REFERENCE_SIZE] = {{1.0, -2.0, 0.5, 10.0, 0.0}, {-3.0, 0.25, 7.0, 0.0, 1.0}};
  double expected[2][REFERENCE_SIZE] = {{1.0, -2.0, 0.5, 10.0, 0.0}, {-3.0, 0.25, 7.0, 0.0, 1.0}};
  double gradients[2][REFERENCE_SIZE];
  struct parameter_block blocks[2] = {make_block("first", values[0], gradients[0], REFERENCE_SIZE), make_block("second", values[1], gradients[1], REFERENCE_SIZE)};
  blocks[1].takes_decay = false;
  struct adamw *adamw = create_optimizer(blocks, 2, settings);
  size_t taken_count = 0;
  for (size_t step = 1; step <= REFERENCE_STEPS; step++) {
    write_gradient((double)step, gradients[0]);
    write_gradient((double)step + 0.5, gradients[1]);
    enum adamw_status status = adamw_step(adamw, NULL);
    taken_count += (status == ADAMW_OK) ? 1 : 0;
    adamw_reference_step(&references[0], expected[0], gradients[0]);
    adamw_reference_step(&references[1], expected[1], gradients[1]);
  }
  adamw_destroy(&adamw);
  size_t failures = unit_test_report(name, "every step of the reference is taken", taken_count == REFERENCE_STEPS);
  char line[NAME_SIZE];
  (void)snprintf(line, sizeof(line), "%s: the first block after 300 steps, as the reference has it", name); // The room fits every name.
  failures += unit_test_close_array(line, tolerance, values[0], expected[0], REFERENCE_SIZE);
  (void)snprintf(line, sizeof(line), "%s: the block without a weight decay, as the reference has it", name); // The room fits every name.
  return failures + unit_test_close_array(line, tolerance, values[1], expected[1], REFERENCE_SIZE);
}

/**
 * Check two steps without a gradient: only the weight decay moves the parameters, and only those of
 * the block that it is for.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_no_gradient(void) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  const struct adamw_settings settings = usual_settings();
  struct test_model model;
  fill_model(&model);
  for (size_t i = 0; i < MODEL_VALUES; i++) {
    model.gradient[i] = 0.0;
  }
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  enum adamw_status first_status = adamw_step(adamw, NULL);
  enum adamw_status status = adamw_step(adamw, NULL);
  adamw_destroy(&adamw);
  static const double decayed[] = {0.998001, -1.996002};
  static const double unchanged[] = {0.5, 3.0};
  size_t failures = unit_test_report("two steps without a gradient", "are taken", first_status == ADAMW_OK && status == ADAMW_OK);
  failures += unit_test_close_array("only the weight decay moves a parameter without a gradient", tolerance, model.values, decayed, 2);
  return failures + unit_test_identical("nothing moves a parameter without a gradient and a decay", &model.values[2], unchanged, 2);
}

/**
 * Check the order of the last line of the algorithm: the decay shrinks the parameter first, and the
 * step of Adam is taken from the rest.
 *
 * The parameter is 2^53, the decay halves it, and the step is 0.5, because epsilon is lost beside
 * the large gradient. From 2^52, a double can take 0.5 away. From 2^53 it can't: the step would get
 * lost, and 2^52 would come out.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_order_of_decay(void) {
  struct adamw_settings settings = usual_settings();
  settings.learning_rate = 0.5;
  settings.weight_decay = 1.0;
  double parameter = 0x1p53;
  double gradient = 0x1p40;
  const struct parameter_block block = make_block("one parameter", &parameter, &gradient, 1);
  struct adamw *adamw = create_optimizer(&block, 1, &settings);
  enum adamw_status status = adamw_step(adamw, NULL);
  adamw_destroy(&adamw);
  size_t failures = unit_test_report("adamw_step()", "takes the step from 2^53", status == ADAMW_OK);
  return failures + unit_test_value("the step is taken from the parameter that has decayed", parameter, 4503599627370495.5);
}

/**
 * Check a learning rate of 0: the moments take the gradient, and no parameter moves.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_learning_rate_of_zero(void) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  struct adamw_settings settings = usual_settings();
  settings.learning_rate = 0.0;
  struct test_model model;
  fill_model(&model);
  struct adamw *adamw = create_optimizer(model.blocks, MODEL_BLOCKS, &settings);
  enum adamw_status status = adamw_step(adamw, NULL);
  const struct model_moments moments = read_moments(adamw);
  adamw_destroy(&adamw);
  static const double values[MODEL_VALUES] = {1.0, -2.0, 0.5, 3.0};
  static const double first_moments[MODEL_VALUES] = {0.05, 0.2, -0.025, -0.1};
  size_t failures = unit_test_report("a step with a learning rate of 0", "is taken", status == ADAMW_OK && moments.step_count == 1);
  failures += unit_test_identical("the parameters after a step with a learning rate of 0", model.values, values, MODEL_VALUES);
  return failures + unit_test_close_array("the first moments after a step with a learning rate of 0", tolerance, moments.first, first_moments, MODEL_VALUES);
}

/**
 * Check blocks of one parameter, that the step ends there, and that a parameter that isn't in the
 * list stays.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_one_parameter(void) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  const struct adamw_settings settings = usual_settings();
  double parameters[] = {1.0, -2.0, 1.0};
  double gradient[] = {0.5, 2.0, 0.5};
  const struct parameter_block blocks[] = {make_block("first", &parameters[0], &gradient[0], 1), make_block("last", &parameters[2], &gradient[2], 1)};
  struct adamw *adamw = create_optimizer(blocks, 2, &settings);
  enum adamw_status status = adamw_step(adamw, NULL);
  adamw_destroy(&adamw);
  const double expected[] = {known_steps[0].parameters[0], -2.0, known_steps[0].parameters[0]};
  size_t failures = unit_test_report("adamw_step()", "steps blocks of one parameter", status == ADAMW_OK);
  return failures + unit_test_close_array("two blocks of one parameter, and the one between them", tolerance, parameters, expected, 3);
}

/** {@inheritdoc} */
size_t run_step_unit_tests(void) {
  const struct adamw_settings settings = usual_settings();
  static const struct adamw_settings other_settings = {.learning_rate = 0.05, .weight_decay = 0.1, .beta1 = 0.8, .beta2 = 0.95, .epsilon = 1e-3};
  size_t failures = check_known_steps();
  failures += check_against_reference("the usual settings", &settings);
  failures += check_against_reference("other betas and another epsilon", &other_settings);
  failures += check_no_gradient();
  failures += check_order_of_decay();
  failures += check_learning_rate_of_zero();
  failures += check_one_parameter();
  return failures;
}
