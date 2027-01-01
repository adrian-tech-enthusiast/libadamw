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
 * @file refusals_main.c
 * @brief A program that makes one call for each kind of refusal of libadamw, to show that
 * the library itself prints nothing.
 */

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include "../include/adamw.h"

/**
 * How many blocks the model has.
 */
#define BLOCKS 1

/**
 * Print what the library says about a call.
 *
 * The line goes to the standard error, where the messages of a library go too. On the standard
 * output it could be written over one of them, because each stream has its own place in the file.
 *
 * @param const char *name
 *   What the call is.
 * @param enum adamw_status status
 *   What it says.
 */
static void print_status(const char *name, enum adamw_status status) {
  const char *sentence = adamw_status_text(status);
  fprintf(stderr, "%s: %s\n", name, sentence);
}

/**
 * Ask for an optimizer with each setting and with each list that is refused.
 *
 * @param const struct parameter_block *blocks
 *   The list of the model, BLOCKS blocks.
 */
static void refuse_settings_and_lists(const struct parameter_block *blocks) {
  struct adamw_settings settings = adamw_default_settings();
  struct adamw *adamw = NULL;
  enum adamw_status status = adamw_create(NULL, BLOCKS, &settings, &adamw);
  print_status("adamw_create() without a list", status);
  status = adamw_create(blocks, 0, &settings, &adamw);
  print_status("adamw_create() with a list without blocks", status);
  settings.epsilon = 0.0;
  status = adamw_create(blocks, BLOCKS, &settings, &adamw);
  print_status("adamw_create() with an epsilon of 0", status);
  settings.beta1 = 1.0;
  status = adamw_create(blocks, BLOCKS, &settings, &adamw);
  print_status("adamw_create() with a beta1 of 1", status);
  settings.weight_decay = 2000.0;
  status = adamw_create(blocks, BLOCKS, &settings, &adamw);
  print_status("adamw_create() with a weight decay that takes everything", status);
  settings.learning_rate = -1.0;
  status = adamw_create(blocks, BLOCKS, &settings, &adamw);
  print_status("adamw_create() with a negative learning rate", status);
}

/**
 * Ask for an optimizer without any memory, and then without the last block only.
 *
 * @param const struct parameter_block *blocks
 *   The list of the model, BLOCKS blocks.
 * @param struct allocator_counter *counter
 *   The counter behind the allocator.
 */
static void refuse_without_memory(const struct parameter_block *blocks, struct allocator_counter *counter) {
  const struct adamw_settings settings = adamw_default_settings();
  struct adamw *adamw = NULL;
  allocator_counter_fail_from(counter, 1);
  enum adamw_status status = adamw_create(blocks, BLOCKS, &settings, &adamw);
  allocator_counter_fail_none(counter);
  print_status("adamw_create() without any memory", status);
  allocator_counter_fail_once(counter, 4);
  status = adamw_create(blocks, BLOCKS, &settings, &adamw);
  allocator_counter_fail_none(counter);
  print_status("adamw_create() without memory for the last block", status);
}

/**
 * Take the steps and the snapshots that are refused.
 *
 * @param const struct parameter_block *blocks
 *   The list of the model. Its block has two parameters.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when there is no optimizer to call them with.
 */
static int refuse_steps_and_snapshots(const struct parameter_block *blocks) {
  const struct adamw_settings settings = adamw_default_settings();
  struct adamw *adamw = NULL;
  enum adamw_status status = adamw_create(blocks, BLOCKS, &settings, &adamw);
  if (status != ADAMW_OK) {
    return EXIT_FAILURE;
  }
  status = adamw_step(NULL, NULL);
  print_status("adamw_step() without an optimizer", status);
  blocks[0].gradient[1] = 1e155;
  status = adamw_step(adamw, NULL);
  print_status("adamw_step() with a gradient above its limit", status);
  blocks[0].gradient[1] = 2.0;
  blocks[0].values[0] = INFINITY;
  status = adamw_step(adamw, NULL);
  print_status("adamw_step() with an infinite parameter", status);
  double moment = 0.0;
  struct adamw_snapshot snapshot = {.first_moments = &moment, .second_moments = &moment, .value_count = 1};
  status = adamw_take_snapshot(adamw, &snapshot);
  print_status("adamw_take_snapshot() with too few values", status);
  adamw_destroy(&adamw);
  return EXIT_SUCCESS;
}

/**
 * Make a call for each kind of refusal, and print whether the library refused it.
 *
 * The standard error goes where the standard output goes, and what comes there is
 * compared with tests/expected/refusals.txt. So a message of the library is seen,
 * wherever it was printed.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when the test can't start.
 */
int main(void) {
  static struct allocator_counter counter;
  const FILE *errors = freopen("/dev/stdout", "a", stderr);
  if (errors == NULL || allocator_counter_start(&counter, NULL) != ALLOCATOR_OK) {
    return EXIT_FAILURE;
  }
  const struct allocator counting_allocator = allocator_counter_functions(&counter);
  if (allocator_set(&counting_allocator) != ALLOCATOR_OK) {
    return EXIT_FAILURE;
  }
  double values[] = {1.0, -2.0};
  double gradient[] = {0.5, 2.0};
  const struct parameter_block blocks[BLOCKS] = {{.name = "weights", .values = values, .gradient = gradient, .count = 2, .takes_decay = true}};
  refuse_settings_and_lists(blocks);
  refuse_without_memory(blocks, &counter);
  return refuse_steps_and_snapshots(blocks);
}
