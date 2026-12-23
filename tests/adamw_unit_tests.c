#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/adamw.h"
#include "unit_test_callbacks.h"
#include "adamw_unit_tests.h"

/**
 * The tolerance of the known-answer checks: the expected values are computed
 * from the update's formulas with the library's named constants, and they
 * agree with the implementation's output within it.
 */
#define ADAMW_TEST_TOLERANCE_KNOWN 1e-13

/**
 * The hyperparameters of the known-answer checks: a learning rate of 0.1 and
 * a weight decay of 0.01, the values the checks' comments compute with.
 */
#define ADAMW_TEST_LEARNING_RATE 0.1
#define ADAMW_TEST_WEIGHT_DECAY 0.01

/**
 * One call of adamw_state_create() that is refused for one of its numbers.
 */
struct adamw_refused_create_row {

  /**
   * What is wrong with the call, said in plain words.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The learning rate of the call.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weight decay of the call.
   *
   * @var double weight_decay.
   */
  double weight_decay;
};

/**
 * Checks the create validation and the moments' start at zero.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_state_create_validation(void) {
  int failures = 0;

  // Invalid arguments give no state.
  if (adamw_state_create(0, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY) != NULL) {
    printf("AdamW: create rejects a zero parameter count\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("AdamW: create rejects a zero parameter count\n  Result:   Test Passed\n\n");
  }
  if (adamw_state_create(-2, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY) != NULL) {
    printf("AdamW: create rejects a negative parameter count\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("AdamW: create rejects a negative parameter count\n  Result:   Test Passed\n\n");
  }
  if (adamw_state_create(2, 0.0, ADAMW_TEST_WEIGHT_DECAY) != NULL) {
    printf("AdamW: create rejects a zero learning rate\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("AdamW: create rejects a zero learning rate\n  Result:   Test Passed\n\n");
  }
  if (adamw_state_create(2, -0.1, ADAMW_TEST_WEIGHT_DECAY) != NULL) {
    printf("AdamW: create rejects a negative learning rate\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("AdamW: create rejects a negative learning rate\n  Result:   Test Passed\n\n");
  }
  if (adamw_state_create(2, ADAMW_TEST_LEARNING_RATE, -0.01) != NULL) {
    printf("AdamW: create rejects a negative weight decay\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("AdamW: create rejects a negative weight decay\n  Result:   Test Passed\n\n");
  }

  // Destroying NULL does nothing and must not crash.
  adamw_state_destroy(NULL);

  // A created state starts at step zero with its two moments at zero, and
  // keeps the block's size and hyperparameters.
  struct adamw_state *state = adamw_state_create(3, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY);
  if (state == NULL) {
    fprintf(stderr, "Error: the test could not create the AdamW state.\n");
    return EXIT_FAILURE;
  }
  const double zeros[] = {0.0, 0.0, 0.0};
  failures += unit_test_array("AdamW: a created state has its first moment at 0", state->first_moment, zeros, 3, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("AdamW: a created state has its second moment at 0", state->second_moment, zeros, 3, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_value("AdamW: a created state is at step zero", (double)state->step_count, 0.0, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_value("AdamW: a created state keeps its learning rate", state->learning_rate, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_value("AdamW: a created state keeps its weight decay", state->weight_decay, ADAMW_TEST_WEIGHT_DECAY, ADAMW_TEST_TOLERANCE_KNOWN);

  adamw_state_destroy(state);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that create refuses a number that isn't finite.
 *
 * Each refused call differs in one number from a call that is accepted.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_state_create_finite(void) {
  // The call that every row changes in one number.
  struct adamw_state *accepted_state = adamw_state_create(2, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY);
  if (accepted_state == NULL) {
    printf("AdamW: create accepts two finite numbers\n  Result:   Test Failed\n\n");
    return EXIT_FAILURE;
  }
  adamw_state_destroy(accepted_state);

  const struct adamw_refused_create_row rows[] = {
    {"a learning rate that is not a number", NAN, ADAMW_TEST_WEIGHT_DECAY},
    {"an infinite learning rate", INFINITY, ADAMW_TEST_WEIGHT_DECAY},
    {"a learning rate of minus infinity", -INFINITY, ADAMW_TEST_WEIGHT_DECAY},
    {"a weight decay that is not a number", ADAMW_TEST_LEARNING_RATE, NAN},
    {"an infinite weight decay", ADAMW_TEST_LEARNING_RATE, INFINITY},
    {"a weight decay of minus infinity", ADAMW_TEST_LEARNING_RATE, -INFINITY},
  };
  const size_t row_count = sizeof(rows) / sizeof(rows[0]);
  int failures = 0;
  for (size_t i = 0; i < row_count; i++) {
    struct adamw_state *state = adamw_state_create(2, rows[i].learning_rate, rows[i].weight_decay);
    if (state != NULL) {
      printf("AdamW: create rejects %s\n  Result:   Test Failed\n\n", rows[i].name);
      failures = failures + 1;
      adamw_state_destroy(state);
    } else {
      printf("AdamW: create rejects %s\n  Result:   Test Passed\n\n", rows[i].name);
    }
  }
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Hand-computes the expected Adam step of one parameter at the second step.
 *
 * The first moment after the first step is (1 - beta1) times the first
 * gradient and the second moment is (1 - beta2) times its square; the second
 * step's gradient joins both moments, the bias correction at t = 2 divides,
 * and the Adam step is the learning rate times the corrected first moment over
 * the corrected second moment's root plus epsilon. Every value follows the
 * update's formulas, so the step matches the library's output within the
 * known-answer tolerance.
 *
 * @param double step_one_gradient
 *   The parameter's gradient at the first step.
 * @param double step_two_gradient
 *   The parameter's gradient at the second step.
 *
 * @return double
 *   The expected Adam step of the parameter at the second step.
 */
static double expected_step_two_adam_step(double step_one_gradient, double step_two_gradient) {
  double squared_first_gradient = step_one_gradient * step_one_gradient;
  double first_moment = ADAMW_BETA1 * ((1.0 - ADAMW_BETA1) * step_one_gradient) + (1.0 - ADAMW_BETA1) * step_two_gradient;
  double second_moment = ADAMW_BETA2 * ((1.0 - ADAMW_BETA2) * squared_first_gradient) + (1.0 - ADAMW_BETA2) * step_two_gradient * step_two_gradient;
  double first_bias_correction = 1.0 - pow(ADAMW_BETA1, 2.0);
  double second_bias_correction = 1.0 - pow(ADAMW_BETA2, 2.0);
  double corrected_first_moment = first_moment / first_bias_correction;
  double corrected_second_moment = second_moment / second_bias_correction;
  double learning_rate_times_moment = ADAMW_TEST_LEARNING_RATE * corrected_first_moment;
  double corrected_root = sqrt(corrected_second_moment);
  double adam_step = learning_rate_times_moment / (corrected_root + ADAMW_EPSILON);
  return adam_step;
}

/**
 * Checks the step against hand-computed known answers over two steps.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_step_known_answer(void) {
  // A 2-value block with the parameters (1, -2), the learning rate 0.1 and
  // the weight decay 0.01, stepped twice with the gradients (0.5, 2) and
  // (-0.25, 1). Every expected value below is computed by hand from the
  // update's formulas with the library's named constants.
  struct adamw_state *state = adamw_state_create(2, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY);
  if (state == NULL) {
    fprintf(stderr, "Error: the test could not create the AdamW state.\n");
    return EXIT_FAILURE;
  }
  double parameters[] = {1.0, -2.0};
  int failures = 0;

  // Step 1, with the gradient (0.5, 2). The moments start at zero, so after
  // the step the first moment is (1 - beta1) * g and the second is
  // (1 - beta2) * g * g. The bias correction at t = 1 divides by
  // (1 - beta1) and (1 - beta2), so the corrected moments are g and g * g,
  // and the corrected second moment's root is |g|. The decay factor is
  // 1 - lr * wd = 1 - 0.001 = 0.999.
  const double decay_factor = 1.0 - ADAMW_TEST_LEARNING_RATE * ADAMW_TEST_WEIGHT_DECAY;
  const double first_gradient[] = {0.5, 2.0};
  if (adamw_step(state, parameters, first_gradient) != 0) {
    fprintf(stderr, "Error: the first step failed in the test.\n");
    adamw_state_destroy(state);
    return EXIT_FAILURE;
  }
  const double expected_first_parameters[] = {
    1.0 * decay_factor - ADAMW_TEST_LEARNING_RATE * 0.5 / (0.5 + ADAMW_EPSILON),
    -2.0 * decay_factor - ADAMW_TEST_LEARNING_RATE * 2.0 / (2.0 + ADAMW_EPSILON),
  };
  failures += unit_test_array("AdamW: the first step's parameters match the hand-computed values", parameters, expected_first_parameters, 2, ADAMW_TEST_TOLERANCE_KNOWN);

  // The moments after the first step: (1 - beta1) * g and (1 - beta2) * g^2.
  const double expected_first_moments[] = {(1.0 - ADAMW_BETA1) * 0.5, (1.0 - ADAMW_BETA1) * 2.0};
  const double expected_second_moments[] = {(1.0 - ADAMW_BETA2) * 0.25, (1.0 - ADAMW_BETA2) * 4.0};
  failures += unit_test_array("AdamW: the first step's first moment", state->first_moment, expected_first_moments, 2, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("AdamW: the first step's second moment", state->second_moment, expected_second_moments, 2, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_value("AdamW: the first step counts as one", (double)state->step_count, 1.0, ADAMW_TEST_TOLERANCE_KNOWN);

  // Step 2, with the gradient (-0.25, 1). The moments carry over and the new
  // gradient joins them:
  //   m2 = beta1 * m1 + (1 - beta1) * g2
  //   v2 = beta2 * v1 + (1 - beta2) * g2 * g2
  // The bias corrections are now 1 - beta1^2 and 1 - beta2^2, the decay
  // factor is the same, and the parameter update is the same formula on the
  // corrected moments, applied to the first step's parameters.
  const double second_gradient[] = {-0.25, 1.0};
  if (adamw_step(state, parameters, second_gradient) != 0) {
    fprintf(stderr, "Error: the second step failed in the test.\n");
    adamw_state_destroy(state);
    return EXIT_FAILURE;
  }

  // The Adam step of each parameter at the second step, hand-computed from
  // the helper: parameter 0 joins g2 = -0.25, parameter 1 joins g2 = 1.
  double adam_step_0 = expected_step_two_adam_step(0.5, -0.25);
  double adam_step_1 = expected_step_two_adam_step(2.0, 1.0);

  const double expected_second_parameters[] = {
    expected_first_parameters[0] * decay_factor - adam_step_0,
    expected_first_parameters[1] * decay_factor - adam_step_1,
  };
  failures += unit_test_array("AdamW: the second step's parameters match the hand-computed values", parameters, expected_second_parameters, 2, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_value("AdamW: the second step counts as two", (double)state->step_count, 2.0, ADAMW_TEST_TOLERANCE_KNOWN);

  adamw_state_destroy(state);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks a zero-gradient run: only the weight decay moves the parameters.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_step_weight_decay_only(void) {
  // A 2-value block with the parameters (2, -0.5), the learning rate 0.1 and
  // the weight decay 0.01, stepped twice with a zero gradient: the moments
  // stay at zero and only the decay moves the parameters, each step by the
  // factor 1 - lr * wd = 0.999. Hand-computed: after two steps the
  // parameters are 2 * 0.999 * 0.999 and -0.5 * 0.999 * 0.999.
  struct adamw_state *state = adamw_state_create(2, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY);
  if (state == NULL) {
    fprintf(stderr, "Error: the test could not create the AdamW state.\n");
    return EXIT_FAILURE;
  }
  double parameters[] = {2.0, -0.5};
  const double zero_gradient[] = {0.0, 0.0};
  if (adamw_step(state, parameters, zero_gradient) != 0) {
    fprintf(stderr, "Error: the first step failed in the test.\n");
    adamw_state_destroy(state);
    return EXIT_FAILURE;
  }
  if (adamw_step(state, parameters, zero_gradient) != 0) {
    fprintf(stderr, "Error: the second step failed in the test.\n");
    adamw_state_destroy(state);
    return EXIT_FAILURE;
  }
  const double decay_factor = 1.0 - ADAMW_TEST_LEARNING_RATE * ADAMW_TEST_WEIGHT_DECAY;
  const double expected_parameters[] = {2.0 * decay_factor * decay_factor, -0.5 * decay_factor * decay_factor};
  int failures = 0;
  failures += unit_test_array("AdamW: the zero-gradient steps apply only the weight decay", parameters, expected_parameters, 2, ADAMW_TEST_TOLERANCE_KNOWN);
  const double zeros[] = {0.0, 0.0};
  failures += unit_test_array("AdamW: the zero gradient leaves the first moment at 0", state->first_moment, zeros, 2, ADAMW_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("AdamW: the zero gradient leaves the second moment at 0", state->second_moment, zeros, 2, ADAMW_TEST_TOLERANCE_KNOWN);

  adamw_state_destroy(state);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the zero-gradient boundary with no weight decay.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_step_zero_gradient_zero_decay(void) {
  // The boundary: with a zero gradient and no weight decay, every term of
  // the update is zero, so the parameters must not move at all, bit for
  // bit.
  struct adamw_state *state = adamw_state_create(3, ADAMW_TEST_LEARNING_RATE, 0.0);
  if (state == NULL) {
    fprintf(stderr, "Error: the test could not create the AdamW state.\n");
    return EXIT_FAILURE;
  }
  double parameters[] = {1.5, -0.25, 4.0};
  const double original_parameters[] = {1.5, -0.25, 4.0};
  const double zero_gradient[] = {0.0, 0.0, 0.0};
  if (adamw_step(state, parameters, zero_gradient) != 0) {
    fprintf(stderr, "Error: the step failed in the test.\n");
    adamw_state_destroy(state);
    return EXIT_FAILURE;
  }
  int failures = 0;
  failures += unit_test_identical("AdamW: a zero gradient with no decay leaves the parameters unchanged", parameters, original_parameters, 3);

  adamw_state_destroy(state);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the determinism of the update: two independent runs over the same
 * inputs give bit-identical output.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_step_determinism(void) {
  // Two states over the same block, stepped three times with the same
  // parameters and the same gradient sequence.
  const int step_count = 3;
  const double gradients[][2] = {{0.5, -0.25}, {-1.0, 0.75}, {0.125, 2.0}};
  double parameters_first[] = {1.0, -2.0};
  double parameters_second[] = {1.0, -2.0};
  struct adamw_state *state_first = adamw_state_create(2, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY);
  struct adamw_state *state_second = adamw_state_create(2, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY);
  if (state_first == NULL || state_second == NULL) {
    fprintf(stderr, "Error: the test could not create the AdamW states.\n");
    adamw_state_destroy(state_first);
    adamw_state_destroy(state_second);
    return EXIT_FAILURE;
  }
  for (int s = 0; s < step_count; s++) {
    if (adamw_step(state_first, parameters_first, gradients[s]) != 0) {
      fprintf(stderr, "Error: a step failed in the test.\n");
      adamw_state_destroy(state_first);
      adamw_state_destroy(state_second);
      return EXIT_FAILURE;
    }
    if (adamw_step(state_second, parameters_second, gradients[s]) != 0) {
      fprintf(stderr, "Error: a step failed in the test.\n");
      adamw_state_destroy(state_first);
      adamw_state_destroy(state_second);
      return EXIT_FAILURE;
    }
  }

  // The two runs ended with bit-identical parameters and moments.
  int failures = 0;
  failures += unit_test_identical("AdamW: the same inputs give the same parameters", parameters_first, parameters_second, 2);
  failures += unit_test_identical("AdamW: the same inputs give the same first moments", state_first->first_moment, state_second->first_moment, 2);
  failures += unit_test_identical("AdamW: the same inputs give the same second moments", state_first->second_moment, state_second->second_moment, 2);

  adamw_state_destroy(state_first);
  adamw_state_destroy(state_second);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the step's argument validation.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_step_validation(void) {
  int failures = 0;

  // A real state refuses a NULL argument anywhere, and a refused step leaves
  // the state untouched, counter included.
  struct adamw_state *state = adamw_state_create(2, ADAMW_TEST_LEARNING_RATE, ADAMW_TEST_WEIGHT_DECAY);
  if (state == NULL) {
    fprintf(stderr, "Error: the test could not create the AdamW state.\n");
    return EXIT_FAILURE;
  }
  double parameters[] = {1.0, 1.0};
  const double gradient[] = {0.5, 0.5};
  if (adamw_step(NULL, parameters, gradient) != 1 || adamw_step(state, NULL, gradient) != 1 || adamw_step(state, parameters, NULL) != 1) {
    printf("AdamW: the step fails on a NULL argument\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("AdamW: the step fails on a NULL argument\n  Result:   Test Passed\n\n");
  }
  failures += unit_test_value("AdamW: a refused step leaves the counter at zero", (double)state->step_count, 0.0, ADAMW_TEST_TOLERANCE_KNOWN);

  adamw_state_destroy(state);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/** {@inheritdoc} */
int run_adamw_unit_tests(void) {
  // Show friendly message.
  printf("------------------- AdamW -------------------\n");

  // Run every check; one failure does not stop the rest.
  int failures = 0;
  if (check_adamw_state_create_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_adamw_state_create_finite() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_adamw_step_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_adamw_step_weight_decay_only() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_adamw_step_zero_gradient_zero_decay() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_adamw_step_determinism() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_adamw_step_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }

  // The tests failed or succeeded.
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
