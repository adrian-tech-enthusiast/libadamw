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
 * @file adamw.h
 * @brief The AdamW optimizer, for all parameters of a model.
 *
 * A program makes one optimizer from the list of its model's parameters. After each backward pass
 * it calls adamw_step(), which reads the gradients that stand in the model, and changes the
 * parameters. All of them move, or none:
 *
 *   struct adamw_settings settings = adamw_default_settings();
 *   settings.learning_rate = 0.01;
 *   struct adamw *adamw = NULL;
 *   if (adamw_create(blocks, block_count, &settings, &adamw) != ADAMW_OK) { ... }
 *   if (adamw_step(adamw, NULL) != ADAMW_OK) { ... }
 *   adamw_destroy(&adamw);
 *
 * The step is algorithm 2 of Loshchilov and Hutter. Its averages and their correction come from
 * Adam, algorithm 1 of Kingma and Ba.
 *
 * Two threads may each use an optimizer of their own at the same time, when their lists share no
 * parameters. One optimizer is for one thread at a time.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. International
 *   Conference on Learning Representations.
 * @see https://arxiv.org/abs/1412.6980
 *   Kingma, D. P. and Ba, J. (2015). Adam: A Method for Stochastic Optimization. International
 *   Conference on Learning Representations.
 */

#ifndef ADAMW_H
#define ADAMW_H

#include <stdbool.h>
#include <stddef.h>
#include <parameter.h>
#include "adamw_status_codes.h"

/**
 * The largest size of a gradient that a step takes: from -1e154 to 1e154. The square of a larger
 * one may not fit in a double.
 */
#define ADAMW_LARGEST_GRADIENT 1e154

/**
 * The largest learning rate. With it, a step can't move a parameter out of the range of a double.
 */
#define ADAMW_LARGEST_LEARNING_RATE 1e100

/**
 * The smallest epsilon. With a smaller one, the step from a snapshot could move a parameter out of
 * the range of a double.
 */
#define ADAMW_SMALLEST_EPSILON 1e-20

/**
 * What a program chooses for a training.
 *
 * Begin with adamw_default_settings(), and change a field by its name. So none is forgotten.
 */
struct adamw_settings {

  /**
   * The learning rate: at least 0, and at most ADAMW_LARGEST_LEARNING_RATE. With 0, a step changes
   * the moments and no parameter.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weight decay, for the blocks whose takes_decay is true: at least 0. Each step multiplies
   * their parameters by 1 - learning_rate * weight_decay, so the product has to be below 1.
   *
   * @var double weight_decay.
   */
  double weight_decay;

  /**
   * The decay of the first moment, which is the moving average of the gradient: at least 0, and
   * below 1.
   *
   * @var double beta1.
   */
  double beta1;

  /**
   * The decay of the second moment, which is the moving average of the squared gradient: at least
   * 0, and below 1.
   *
   * @var double beta2.
   */
  double beta2;

  /**
   * What keeps the divisor sqrt(v_hat) + epsilon away from 0: finite, and at least
   * ADAMW_SMALLEST_EPSILON.
   *
   * @var double epsilon.
   */
  double epsilon;
};

/**
 * Which value a step refused.
 */
struct adamw_error {

  /**
   * The place of its block in the list; SIZE_MAX when no value was refused.
   *
   * @var size_t block.
   */
  size_t block;

  /**
   * Its place in the block; SIZE_MAX when no value was refused.
   *
   * @var size_t place.
   */
  size_t place;

  /**
   * True when it is a value of the gradient, and false when it is a parameter.
   *
   * @var bool is_in_gradient.
   */
  bool is_in_gradient;

  /**
   * The value itself; NaN when no value was refused.
   *
   * @var double value.
   */
  double value;
};

/**
 * Everything that an optimizer knows between two steps, in arrays of the program. A training that
 * is stopped goes on from it as if it had never stopped.
 */
struct adamw_snapshot {

  /**
   * The settings.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;

  /**
   * How many steps there were.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * The first moment of each parameter, block after block, in the order of the list.
   *
   * @var double *first_moments.
   */
  double *first_moments;

  /**
   * The second moment of each parameter, in the same order.
   *
   * @var double *second_moments.
   */
  double *second_moments;

  /**
   * How many values each of the two arrays has: as many as the list has parameters.
   * parameter_count_values() counts them.
   *
   * @var size_t value_count.
   */
  size_t value_count;
};

/**
 * The optimizer of one model: its list of parameters, the settings, the number of steps, and two
 * moments for each parameter.
 */
struct adamw;

/**
 * Give the settings of the paper: a learning rate of 0.001, beta1 of 0.9, beta2 of 0.999 and an
 * epsilon of 1e-8, as in line 1 of its algorithm 2. The paper names no weight decay. It is 0.01
 * here, as in PyTorch.
 *
 * @return struct adamw_settings
 *   The settings.
 */
struct adamw_settings adamw_default_settings(void);

/**
 * Tell whether an optimizer takes some settings, and if not, why.
 *
 * @param const struct adamw_settings *settings
 *   The settings.
 *
 * @return enum adamw_status
 *   ADAMW_OK, or the first thing that is wrong: ADAMW_BAD_ARGUMENT for NULL,
 *   ADAMW_BAD_LEARNING_RATE, ADAMW_BAD_WEIGHT_DECAY, ADAMW_BAD_BETA or ADAMW_BAD_EPSILON.
 */
enum adamw_status adamw_check_settings(const struct adamw_settings *settings);

/**
 * Make an optimizer for the parameters of a model, before their first step. Both moments of each
 * parameter are 0.
 *
 * It keeps a copy of the list and of the settings, so both may go away after the call. The
 * parameters and their gradients still belong to the model, and have to stay where they are.
 *
 * A block that isn't in the list doesn't move. So a program leaves a block out to keep it as it is.
 *
 * @param const struct parameter_block *blocks
 *   The list of the parameters, which the model fills. Each block has a gradient.
 * @param size_t block_count
 *   How many blocks it has.
 * @param const struct adamw_settings *settings
 *   The settings.
 * @param struct adamw **adamw_out
 *   Receives the optimizer, or NULL when there is none. Give it back with adamw_destroy().
 *
 * @return enum adamw_status
 *   ADAMW_OK. ADAMW_BAD_ARGUMENT when a pointer is NULL. What adamw_check_settings() says about the
 *   settings. ADAMW_BAD_LIST for a list that isn't complete. ADAMW_NO_MEMORY.
 */
enum adamw_status adamw_create(const struct parameter_block *blocks, size_t block_count, const struct adamw_settings *settings, struct adamw **adamw_out);

/**
 * Give the memory of an optimizer back, and set the pointer of the caller to NULL. The parameters
 * stay as they are.
 *
 * @param struct adamw **adamw
 *   The address of the pointer to the optimizer. Nothing happens for NULL, nor for a pointer that
 *   is NULL already.
 */
void adamw_destroy(struct adamw **adamw);

/**
 * Take one step: change every parameter by its gradient.
 *
 * For a parameter theta with the gradient g, at the step t, counted from 1:
 *
 * Formula: m_t = beta1 * m_(t-1) + (1 - beta1) * g
 * Formula: v_t = beta2 * v_(t-1) + (1 - beta2) * g * g
 * Formula: m_hat = m_t / (1 - beta1^t)
 * Formula: v_hat = v_t / (1 - beta2^t)
 * Formula: theta = theta * (1 - learning_rate * weight_decay)
 * Formula: theta = theta - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
 *
 * The step counts itself first, which is line 4 of algorithm 2 of Loshchilov and Hutter. The first
 * four formulas are its lines 7 to 10, and the last two are its line 12. The paper takes
 * lambda * theta away there, so its lambda is learning_rate * weight_decay here. For its schedule
 * multiplier, a program calls adamw_set_learning_rate() between two steps.
 *
 * A step happens as a whole, or not at all: a refused one changes no parameter of any block and
 * nothing of the optimizer, and the next one may follow. A step that isn't refused leaves every
 * parameter finite. This holds while numbers are rounded to the nearest one, which is the default.
 *
 * @param struct adamw *adamw
 *   The optimizer.
 * @param struct adamw_error *error_out
 *   Receives which value was refused; NULL when nobody asks. Without a refused value, its places
 *   are SIZE_MAX and its value is NaN.
 *
 * @return enum adamw_status
 *   ADAMW_OK. ADAMW_BAD_ARGUMENT without an optimizer. ADAMW_NOT_FINITE when a parameter or a value
 *   of the gradient is NaN or infinite. ADAMW_TOO_LARGE when a value of the gradient is above
 *   ADAMW_LARGEST_GRADIENT in size.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov and Hutter, 2019, algorithm 2, lines 4, 7 to 10 and 12.
 */
enum adamw_status adamw_step(struct adamw *adamw, struct adamw_error *error_out);

/**
 * Change the learning rate, from the next step on. The moments stay. So a training can begin with
 * small steps, or go on with smaller ones when the loss doesn't fall any more.
 *
 * @param struct adamw *adamw
 *   The optimizer.
 * @param double learning_rate
 *   The new learning rate, with the limits of the settings.
 *
 * @return enum adamw_status
 *   ADAMW_OK. ADAMW_BAD_ARGUMENT without an optimizer. ADAMW_BAD_LEARNING_RATE, or
 *   ADAMW_BAD_WEIGHT_DECAY when its product with the weight decay is 1 or more. The old one stays
 *   then.
 */
enum adamw_status adamw_set_learning_rate(struct adamw *adamw, double learning_rate);

/**
 * Begin again: both moments of each parameter and the number of steps are 0 then, as in a new
 * optimizer. The settings and the parameters stay.
 *
 * @param struct adamw *adamw
 *   The optimizer.
 *
 * @return enum adamw_status
 *   ADAMW_OK, or ADAMW_BAD_ARGUMENT without an optimizer.
 */
enum adamw_status adamw_reset(struct adamw *adamw);

/**
 * Copy everything that an optimizer knows into arrays of the program, which can write them to a
 * file. The parameters aren't in it: parameter_copy_to_array() copies those.
 *
 * @param const struct adamw *adamw
 *   The optimizer.
 * @param struct adamw_snapshot *snapshot
 *   The snapshot. The program sets its two arrays and their value_count before the call. The call
 *   writes the values, the settings and the number of steps.
 *
 * @return enum adamw_status
 *   ADAMW_OK. ADAMW_BAD_ARGUMENT when a pointer is NULL, also one of the two arrays, and when the
 *   two share memory. ADAMW_WRONG_FORM for another value_count than the optimizer's. Nothing is
 *   written then.
 */
enum adamw_status adamw_take_snapshot(const struct adamw *adamw, struct adamw_snapshot *snapshot);

/**
 * Put a snapshot back into an optimizer, in place of everything that it knew. With the parameters
 * of the same moment, the next steps are those of the training that was stopped, bit for bit.
 *
 * @param struct adamw *adamw
 *   The optimizer, for the same list of parameters.
 * @param const struct adamw_snapshot *snapshot
 *   The snapshot.
 *
 * @return enum adamw_status
 *   ADAMW_OK. Everything else leaves the optimizer as it was: ADAMW_BAD_ARGUMENT when a pointer is
 *   NULL, also one of the two arrays, and when the two share memory. What adamw_check_settings()
 *   says about the settings. ADAMW_NOT_FINITE for a moment that is NaN or infinite.
 *   ADAMW_WRONG_FORM for another value_count than the optimizer's, for a negative second moment,
 *   for a first moment that is larger than any gradient could make it, for moments without a step,
 *   and for more than 2^53 steps.
 */
enum adamw_status adamw_restore_snapshot(struct adamw *adamw, const struct adamw_snapshot *snapshot);

#endif // ADAMW_H
