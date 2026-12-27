/**
 * @file allocation_unit_tests.c
 * @brief The unit tests of what happens when the memory is missing.
 */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../src/adamw_state.h"
#include "allocation_unit_tests.h"

/**
 * Room for the name of a check: its text, and two numbers of up to 20 digits.
 */
#define NAME_SIZE 128

/**
 * The settings of every state here.
 */
static const struct adamw_settings job_settings = {.learning_rate = 0.1, .weight_decay = 0.01};

/**
 * How a job can end.
 */
enum job_result {
  JOB_DONE,
  JOB_REFUSED,
  JOB_WRONG
};

/**
 * One job that allocates.
 */
struct allocating_job {
  /**
   * What the job is, for the pass or fail line.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Does the job, and frees everything. JOB_REFUSED says that memory was missing
   * and that the library reported it as its header says.
   *
   * @var enum job_result (*run)(void).
   */
  enum job_result (*run)(void);

  /**
   * How often the job asks for memory.
   *
   * @var size_t call_count.
   */
  size_t call_count;
};

/**
 * Creates a state, and looks at the start of its moments.
 *
 * @return enum job_result
 *   How the job ended.
 */
static enum job_result create_state(void) {
  struct adamw_state *state = adamw_state_create(2, &job_settings);
  if (state == NULL) {
    return JOB_REFUSED;
  }
  const double sum = state->first_moment[0] + state->first_moment[1] + state->second_moment[0] + state->second_moment[1];
  adamw_state_destroy(state);
  return (sum == 0.0) ? JOB_DONE : JOB_WRONG;
}

/**
 * Creates a state and makes two steps, which need no memory.
 *
 * @return enum job_result
 *   How the job ended.
 */
static enum job_result make_steps(void) {
  struct adamw_state *state = adamw_state_create(2, &job_settings);
  if (state == NULL) {
    return JOB_REFUSED;
  }
  double parameters[] = {1.0, -2.0};
  const double gradient[] = {0.5, 2.0};
  int status = adamw_step(state, parameters, gradient);
  status += adamw_step(state, parameters, gradient);
  adamw_state_destroy(state);
  return (status == 0) ? JOB_DONE : JOB_WRONG;
}

/**
 * Does one job with enough memory, and then with each of its allocations failing:
 * first only that one, and then all from that one on.
 *
 * @param const struct allocating_job *job
 *   The job.
 * @param struct allocator_counter *counter
 *   The counter behind the allocator. It has no block now.
 *
 * @return int
 *   The number of failures: 0 or 1.
 */
static int check_job(const struct allocating_job *job, struct allocator_counter *counter) {
  const size_t earlier_call_count = allocator_counter_calls(counter);
  const enum job_result result = job->run();
  const size_t call_count = allocator_counter_calls(counter) - earlier_call_count;
  int is_right = (result == JOB_DONE && call_count == job->call_count);
  for (size_t i = 1; i <= call_count; i++) {
    allocator_counter_fail_once(counter, i);
    const enum job_result result_of_one = job->run();
    allocator_counter_fail_from(counter, i);
    const enum job_result result_of_all = job->run();
    allocator_counter_fail_none(counter);
    const size_t block_count = allocator_counter_blocks(counter);
    if (result_of_one != JOB_REFUSED || result_of_all != JOB_REFUSED || block_count != 0) {
      printf("  Allocation %zu fails: results %d and %d, and %zu blocks are left.\n", i, (int)result_of_one, (int)result_of_all, block_count);
      is_right = 0;
    }
  }
  char name[NAME_SIZE];
  snprintf(name, sizeof(name), "it asks for memory %zu times (%zu), and reports each failure", job->call_count, call_count);
  return unit_test_report(job->name, is_right, name);
}

/** {@inheritdoc} */
int run_allocation_unit_tests(struct allocator_counter *counter) {
  const struct allocating_job jobs[] = {
    {"adamw_state_create()", create_state, 3},
    {"adamw_state_create() and two steps", make_steps, 3}
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(jobs) / sizeof(jobs[0]); i++) {
    failure_count += check_job(&jobs[i], counter);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
