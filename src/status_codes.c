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
 * @file status_codes.c
 * @brief The sentence for each answer.
 */

#include "../include/adamw.h"

/** {@inheritdoc} */
const char* adamw_status_text(enum adamw_status status) {
  switch (status) {
    case ADAMW_OK:
      return "It worked.";
    case ADAMW_BAD_ARGUMENT:
      return "The call is wrong: a pointer is NULL, or the two arrays of a snapshot share memory.";
    case ADAMW_NO_MEMORY:
      return "There is not enough memory.";
    case ADAMW_BAD_LEARNING_RATE:
      return "The learning rate is outside its limits.";
    case ADAMW_BAD_WEIGHT_DECAY:
      return "The weight decay is negative, or too large for the learning rate.";
    case ADAMW_BAD_BETA:
      return "A beta isn't at least 0 and below 1.";
    case ADAMW_BAD_EPSILON:
      return "Epsilon is too small, or it isn't finite.";
    case ADAMW_BAD_LIST:
      return "The list of the parameters isn't complete.";
    case ADAMW_NOT_FINITE:
      return "A number is NaN or infinite.";
    case ADAMW_TOO_LARGE:
      return "A value of the gradient is too large.";
    case ADAMW_WRONG_FORM:
      return "The snapshot doesn't fit the optimizer.";
    default:
      return "This number is no status of libadamw.";
  }
}
