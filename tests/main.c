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
 * @file main.c
 * @brief The unit tests of libadamw.
 */

#include <allocator_counter_groups.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "life_unit_tests.h"
#include "settings_unit_tests.h"
#include "snapshot_unit_tests.h"
#include "status_unit_tests.h"
#include "step_limits_unit_tests.h"
#include "step_unit_tests.h"

/**
 * Run every group. A group that leaves a block of memory fails.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  static const struct unit_test_group groups[] = {
    {"the sentence for each status", run_status_unit_tests, NULL},
    {"the settings", run_settings_unit_tests, NULL},
    {"the life of an optimizer", run_life_unit_tests, NULL},
    {"the numbers of a step", run_step_unit_tests, NULL},
    {"the limits of a step", run_step_limits_unit_tests, NULL},
    {"snapshots", run_snapshot_unit_tests, NULL},
    {"missing memory", run_allocation_unit_tests, NULL},
  };
  return allocator_counter_run_groups(groups, sizeof(groups) / sizeof(groups[0]));
}
