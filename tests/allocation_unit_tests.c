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

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/adamw.h"
#include "allocation_unit_tests.h"
#include "test_model.h"

/**
 * How often an optimizer asks for memory: for itself, for its list, and for each of its two
 * moments.
 */
#define REQUEST_COUNT 4

/**
 * Create an optimizer and take two steps, which need no memory.
 *
 * @param void *context
 *   Nothing.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result create_and_step(void *context) {
  (void)context;
  const struct adamw_settings settings = usual_settings();
  struct test_model model;
  fill_model(&model);
  struct adamw *adamw = NULL;
  enum adamw_status status = adamw_create(model.blocks, MODEL_BLOCKS, &settings, &adamw);
  if (status == ADAMW_NO_MEMORY && adamw == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  enum adamw_status first_status = adamw_step(adamw, NULL);
  enum adamw_status second_status = adamw_step(adamw, NULL);
  adamw_destroy(&adamw);
  bool are_steps_taken = (first_status == ADAMW_OK && second_status == ADAMW_OK);
  return (status == ADAMW_OK && are_steps_taken) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = create_and_step, .request_count = REQUEST_COUNT};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &counted_job);
  int failures = unit_test_report("an optimizer and two steps", result.is_right, result.text);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
