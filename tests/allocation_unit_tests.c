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
 * @file allocation_unit_tests.c
 * @brief The unit tests of what happens when the memory is missing.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/adamw.h"
#include "allocation_unit_tests.h"

/**
 * How often a state asks for memory: for itself, and for each of its two moments.
 */
#define STATE_REQUESTS 3

/**
 * Create a state and take two steps, which need no memory.
 *
 * @param void *context
 *   Nothing.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result create_and_step(void *context) {
  (void)context;
  const struct adamw_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01};
  struct adamw_state *state = adamw_state_create(2, &settings);
  if (state == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  double parameters[] = {1.0, -2.0};
  const double gradient[] = {0.5, 2.0};
  int status = adamw_step(state, parameters, gradient);
  status += adamw_step(state, parameters, gradient);
  adamw_state_destroy(state);
  return (status == 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = create_and_step, .request_count = STATE_REQUESTS};
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
  int failures = unit_test_report("a state and two steps", is_right, text);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
