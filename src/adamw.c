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
 * @file adamw.c
 * @brief The life of an optimizer: its start, its end, and a new beginning.
 */

#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <allocator.h>
#include <allocator_arrays.h>
#include <num.h>
#include <parameter.h>
#include "../include/adamw.h"
#include "state.h"

/**
 * How many arrays of numbers an optimizer has.
 */
#define ARRAY_COUNT 2

/**
 * List the arrays of numbers of an optimizer with their sizes. They are made and freed with this
 * list, so another array needs one line here. The copy of the program's list holds no numbers, and
 * stands beside it.
 *
 * @param struct adamw *adamw
 *   The optimizer, whose number of values is set.
 * @param struct allocator_array arrays_out[static ARRAY_COUNT]
 *   Receives the list.
 */
static void list_arrays(struct adamw *adamw, struct allocator_array arrays_out[static ARRAY_COUNT]) {
  arrays_out[0] = (struct allocator_array){.doubles = &adamw->first_moments, .count = adamw->value_count};
  arrays_out[1] = (struct allocator_array){.doubles = &adamw->second_moments, .count = adamw->value_count};
}

/**
 * Get the memory of an optimizer.
 *
 * @param size_t block_count
 *   How many blocks the list has.
 * @param size_t value_count
 *   How many values all of them have.
 *
 * @return struct adamw*
 *   The optimizer, without its list and its settings, or NULL when there is no memory.
 */
static struct adamw* get_memory(size_t block_count, size_t value_count) {
  struct adamw *adamw = allocator_allocate_zeroed(1, sizeof(*adamw));
  if (adamw == NULL) {
    return NULL;
  }
  adamw->block_count = block_count;
  adamw->value_count = value_count;
  adamw->blocks = allocator_allocate(block_count, sizeof(*adamw->blocks));
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(adamw, arrays);
  enum allocator_status status = allocator_create_arrays(arrays, ARRAY_COUNT);
  if (adamw->blocks == NULL || status != ALLOCATOR_OK) {
    adamw_destroy(&adamw);
  }
  return adamw;
}

/**
 * Tell whether an optimizer can step a list, and count its values.
 *
 * @param const struct parameter_block *blocks
 *   The list.
 * @param size_t block_count
 *   How many blocks it has.
 * @param size_t *value_count_out
 *   Receives how many values all blocks have, when the optimizer can.
 *
 * @return bool
 *   true when it is complete and its blocks have gradients; otherwise false.
 */
static bool can_list_step(const struct parameter_block *blocks, size_t block_count, size_t *value_count_out) {
  if (parameter_count_values(blocks, block_count, value_count_out) != PARAMETER_OK) {
    return false;
  }

  // Either every block of a complete list has a gradient, or none has one.
  return parameter_check(blocks, block_count) == PARAMETER_OK && blocks[0].gradient != NULL;
}

/**
 * Make an optimizer with copies of a list and of its settings, which were checked.
 *
 * @param const struct parameter_block *blocks
 *   The list.
 * @param size_t block_count
 *   How many blocks it has.
 * @param size_t value_count
 *   How many values all of them have.
 * @param const struct adamw_settings *settings
 *   The settings.
 *
 * @return struct adamw*
 *   The optimizer, which adamw_destroy() frees. NULL when there is no memory.
 */
static struct adamw* make_optimizer(const struct parameter_block *blocks, size_t block_count, size_t value_count, const struct adamw_settings *settings) {
  struct adamw *adamw = get_memory(block_count, value_count);
  if (adamw == NULL) {
    return NULL;
  }
  memcpy(adamw->blocks, blocks, block_count * sizeof(*blocks));
  adamw->settings = *settings;
  return adamw;
}

/** {@inheritdoc} */
enum adamw_status adamw_create(const struct parameter_block *blocks, size_t block_count, const struct adamw_settings *settings, struct adamw **adamw_out) {
  if (adamw_out == NULL) {
    return ADAMW_BAD_ARGUMENT;
  }
  *adamw_out = NULL;
  if (blocks == NULL) {
    return ADAMW_BAD_ARGUMENT;
  }
  enum adamw_status status = adamw_check_settings(settings);
  if (status != ADAMW_OK) {
    return status;
  }
  size_t value_count = 0;
  if (!can_list_step(blocks, block_count, &value_count)) {
    return ADAMW_BAD_LIST;
  }
  *adamw_out = make_optimizer(blocks, block_count, value_count, settings);
  return (*adamw_out == NULL) ? ADAMW_NO_MEMORY : ADAMW_OK;
}

/** {@inheritdoc} */
void adamw_destroy(struct adamw **adamw) {
  if (adamw == NULL || *adamw == NULL) {
    return;
  }
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(*adamw, arrays);
  allocator_free_arrays(arrays, ARRAY_COUNT);
  allocator_free((*adamw)->blocks);
  allocator_free(*adamw);
  *adamw = NULL;
}

/** {@inheritdoc} */
enum adamw_status adamw_set_learning_rate(struct adamw *adamw, double learning_rate) {
  if (adamw == NULL) {
    return ADAMW_BAD_ARGUMENT;
  }
  struct adamw_settings settings = adamw->settings;
  settings.learning_rate = learning_rate;
  enum adamw_status status = adamw_check_settings(&settings);
  if (status == ADAMW_OK) {
    adamw->settings = settings;
  }
  return status;
}

/** {@inheritdoc} */
enum adamw_status adamw_reset(struct adamw *adamw) {
  if (adamw == NULL) {
    return ADAMW_BAD_ARGUMENT;
  }
  num_clear(adamw->first_moments, adamw->value_count);
  num_clear(adamw->second_moments, adamw->value_count);
  adamw->step_count = 0;
  return ADAMW_OK;
}
