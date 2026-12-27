/**
 * @file main.c
 * @brief The unit tests of libadamw.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "state_unit_tests.h"
#include "step_limits_unit_tests.h"
#include "step_unit_tests.h"

/**
 * Run every group. A group that leaves a block of memory fails.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  if (allocator_counter_install(counter) != 0) {
    (void)unit_test_report("the counter", 0, "stands before malloc()");  // The program ends with a failure anyway.
    return EXIT_FAILURE;
  }
  static const struct unit_test_group groups[] = {
    {"the state", run_state_unit_tests},
    {"the numbers of a step", run_step_unit_tests},
    {"the limits of a step", run_step_limits_unit_tests},
    {"missing memory", run_allocation_unit_tests},
  };
  size_t group_count = sizeof(groups) / sizeof(groups[0]);
  return unit_test_run_groups(groups, group_count, allocator_counter_blocks_of_context, counter);
}
