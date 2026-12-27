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
#include "test_memory.h"

/**
 * How often a state asks for memory: for itself, and for each of its two moments.
 */
#define STATE_REQUESTS 3

/**
 * The most rounds of the job below, which is more than its requests.
 */
#define MOST_ROUNDS 10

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
  struct allocator_counter *counter = test_memory_counter();
  const struct allocator_counter_report report = allocator_counter_fail_each(counter, create_and_step, NULL, MOST_ROUNDS);
  int failures = unit_test_report("a state and two steps", report.failed_count == STATE_REQUESTS, "they ask for memory 3 times");
  failures += unit_test_report("adamw_state_create()", report.wrong_count == 0, "it gives NULL for each request that fails, and leaves no block");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
