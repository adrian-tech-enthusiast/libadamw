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
 * @file status_unit_tests.c
 * @brief The tests of the sentences for the statuses.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/adamw_status_codes.h"
#include "status_unit_tests.h"

/**
 * A status and its sentence.
 */
struct status_test {

  /**
   * What it is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The status.
   *
   * @var enum adamw_status status.
   */
  enum adamw_status status;

  /**
   * Its sentence.
   *
   * @var const char *expected.
   */
  const char *expected;
};

/**
 * Every status, and the numbers right before and behind them, which are none.
 */
static const struct status_test status_tests[] = {
  {"the sentence for ADAMW_OK", ADAMW_OK, "It is done."},
  {"the sentence for ADAMW_BAD_ARGUMENT", ADAMW_BAD_ARGUMENT, "A pointer is NULL, or the two arrays of a snapshot share memory."},
  {"the sentence for ADAMW_NO_MEMORY", ADAMW_NO_MEMORY, "There is no memory for the moments."},
  {"the sentence for ADAMW_BAD_LEARNING_RATE", ADAMW_BAD_LEARNING_RATE, "The learning rate is outside its limits."},
  {"the sentence for ADAMW_BAD_WEIGHT_DECAY", ADAMW_BAD_WEIGHT_DECAY, "The weight decay is negative, or too large for the learning rate."},
  {"the sentence for ADAMW_BAD_BETA", ADAMW_BAD_BETA, "A beta isn't at least 0 and below 1."},
  {"the sentence for ADAMW_BAD_EPSILON", ADAMW_BAD_EPSILON, "Epsilon is too small, or it isn't finite."},
  {"the sentence for ADAMW_BAD_LIST", ADAMW_BAD_LIST, "The list of the parameters isn't complete."},
  {"the sentence for ADAMW_NOT_FINITE", ADAMW_NOT_FINITE, "A number is NaN or infinite."},
  {"the sentence for ADAMW_TOO_LARGE", ADAMW_TOO_LARGE, "A value of the gradient is too large."},
  {"the sentence for ADAMW_WRONG_FORM", ADAMW_WRONG_FORM, "The snapshot doesn't fit the optimizer."},
  {"the sentence for the number behind them", (enum adamw_status)(ADAMW_WRONG_FORM + 1), "This isn't a status of libadamw."},
  {"the sentence for the number before them", (enum adamw_status)-1, "This isn't a status of libadamw."},
};

/** {@inheritdoc} */
int run_status_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(status_tests) / sizeof(status_tests[0]); i++) {
    const char *text = adamw_status_text(status_tests[i].status);
    failure_count += unit_test_text(status_tests[i].name, text, status_tests[i].expected);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
