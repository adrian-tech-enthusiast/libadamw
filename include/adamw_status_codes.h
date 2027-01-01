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
 * @file adamw_status_codes.h
 * @brief Every answer that libadamw can give, with a sentence for each one.
 *
 * adamw.h includes this file, so a program doesn't have to.
 */

#ifndef ADAMW_STATUS_CODES_H
#define ADAMW_STATUS_CODES_H

/**
 * What a function of this library says about its work.
 */
enum adamw_status {

  /**
   * It is done.
   */
  ADAMW_OK = 0,

  /**
   * The call is wrong: a pointer is NULL, or the two arrays of a snapshot share memory.
   */
  ADAMW_BAD_ARGUMENT = 1,

  /**
   * There is no memory for the moments.
   */
  ADAMW_NO_MEMORY = 2,

  /**
   * The learning rate is negative, above ADAMW_LARGEST_LEARNING_RATE, or NaN.
   */
  ADAMW_BAD_LEARNING_RATE = 3,

  /**
   * The weight decay is negative or NaN, or its product with the learning rate is 1 or more: a step
   * would take all of a parameter away then, or turn its sign.
   */
  ADAMW_BAD_WEIGHT_DECAY = 4,

  /**
   * One of the two betas is negative, 1 or more, or NaN.
   */
  ADAMW_BAD_BETA = 5,

  /**
   * Epsilon is below ADAMW_SMALLEST_EPSILON, or it isn't finite.
   */
  ADAMW_BAD_EPSILON = 6,

  /**
   * The list of parameters is refused by parameter_check(), a block has no gradient, or a gradient
   * shares memory with parameters or with another gradient.
   */
  ADAMW_BAD_LIST = 7,

  /**
   * A parameter or a value of the gradient is NaN or infinite, or a value of a snapshot.
   */
  ADAMW_NOT_FINITE = 8,

  /**
   * A value of the gradient is above ADAMW_LARGEST_GRADIENT in size.
   */
  ADAMW_TOO_LARGE = 9,

  /**
   * A snapshot doesn't fit: it has another number of values, or numbers that no steps can have
   * left behind.
   */
  ADAMW_WRONG_FORM = 10,
};

/**
 * Say in a sentence what a status means.
 *
 * @param enum adamw_status status
 *   The status.
 *
 * @return const char*
 *   The sentence. A number that isn't one of them has a sentence too.
 */
const char* adamw_status_text(enum adamw_status status);

#endif // ADAMW_STATUS_CODES_H
