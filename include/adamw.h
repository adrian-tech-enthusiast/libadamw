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
 * @brief One step of the AdamW optimizer, over a flat array of parameters.
 *
 * A program creates a state for each block of parameters, takes every step of the
 * block with it, and destroys it at the end. A step is taken as a whole, or refused.
 *
 * The step is algorithm 2 of Loshchilov and Hutter. Its averages and their
 * correction come from Adam, algorithm 1 of Kingma and Ba.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay
 *   Regularization. International Conference on Learning Representations.
 * @see https://arxiv.org/abs/1412.6980
 *   Kingma, D. P. and Ba, J. (2015). Adam: A Method for Stochastic
 *   Optimization. International Conference on Learning Representations.
 */

#ifndef ADAMW_H
#define ADAMW_H

/**
 * The decay of the first moment, which is the moving average of the gradient.
 *
 * It is 0.9, as in line 1 of algorithm 2 of Loshchilov and Hutter.
 */
#define ADAMW_BETA1 0.9

/**
 * The decay of the second moment, which is the moving average of the squared
 * gradient.
 *
 * It is 0.999, as in line 1 of algorithm 2 of Loshchilov and Hutter.
 */
#define ADAMW_BETA2 0.999

/**
 * What keeps the divisor sqrt(v_hat) + epsilon away from zero.
 *
 * It is 1e-8, as in line 1 of algorithm 2 of Loshchilov and Hutter.
 */
#define ADAMW_EPSILON 1e-8

/**
 * The largest size of a gradient that a step takes: from -1e154 to 1e154. The
 * square of a larger one may not fit in a double.
 */
#define ADAMW_LARGEST_GRADIENT 1e154

/**
 * The largest learning rate that a state takes. With it, a step can't move a
 * parameter out of the range of a double. It is a round number: the range alone
 * would allow one up to about 1e291.
 */
#define ADAMW_LARGEST_LEARNING_RATE 1e100

/**
 * What a caller chooses for a block of parameters.
 */
struct adamw_settings {

  /**
   * The learning rate of every step: above 0, and at most
   * ADAMW_LARGEST_LEARNING_RATE.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weight decay: finite, and at least 0. Every step multiplies the
   * parameters by 1 - learning_rate * weight_decay, so the product has to be
   * below 1. A block that has no decay takes 0.
   *
   * @var double weight_decay.
   */
  double weight_decay;
};

/**
 * The state of one block of parameters between its steps: the block's size and
 * settings, the number of steps, and the two moments of every parameter.
 *
 * adamw_state_create() makes it, and adamw_state_destroy() frees it. Each block
 * has a state of its own.
 */
struct adamw_state;

/**
 * Create the state of one block of parameters, before its first step.
 *
 * Both moments of every parameter start at 0.
 *
 * @param int parameter_count
 *   The number of parameters in the block, at least 1.
 * @param const struct adamw_settings *settings
 *   The settings. The state keeps a copy, so they may change or go away after the
 *   call.
 *
 * @return struct adamw_state*
 *   The state, which adamw_state_destroy() frees. NULL for a number of parameters
 *   below 1, without settings, for settings outside their limits, or when the
 *   memory is missing.
 */
struct adamw_state* adamw_state_create(int parameter_count, const struct adamw_settings *settings);

/**
 * Free a state.
 *
 * @param struct adamw_state *state
 *   The state. NULL is allowed, and nothing happens then.
 */
void adamw_state_destroy(struct adamw_state *state);

/**
 * Take one step: change every parameter of a block by its gradient.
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
 * The step counts itself first, which is line 4 of algorithm 2 of Loshchilov and
 * Hutter. The first four formulas are its lines 7 to 10, and the last two are its
 * line 12. The paper takes lambda * theta away there, so its
 * lambda is learning_rate * weight_decay here. Its schedule multiplier is always 1.
 *
 * A step happens as a whole, or not at all: a refused one changes neither the
 * parameters nor the state, and the next one may follow. A step that isn't refused
 * leaves every parameter finite. This holds while numbers are rounded to the nearest
 * one, which is the default.
 *
 * The parameters and the gradient may be one array, or overlap: every parameter
 * changes by the gradient that was there before the call.
 *
 * @param struct adamw_state *state
 *   The state of the block.
 * @param double *parameters
 *   The parameters, as many as the state was created for. Each has to be finite.
 *   They are changed in place.
 * @param const double *gradient
 *   The gradient, one value for each parameter. Each has to be from
 *   -ADAMW_LARGEST_GRADIENT to ADAMW_LARGEST_GRADIENT.
 *
 * @return int
 *   0 on success. 1 when a pointer is NULL, or when a parameter or a value of the
 *   gradient is outside its limits.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov and Hutter, 2019, algorithm 2, lines 4, 7 to 10 and 12.
 */
int adamw_step(struct adamw_state *state, double *parameters, const double *gradient);

/**
 * Tell whether adamw_step() would take a step. It changes nothing.
 *
 * It is for a program whose model has several blocks: it asks for each of them before the
 * first one steps, so that all of them move or none. adamw_step() asks the same question
 * itself, so nobody has to ask it for a single block.
 *
 * @param const struct adamw_state *state
 *   The state of the block, or NULL.
 * @param const double *parameters
 *   The parameters, as many as the state was created for, or NULL.
 * @param const double *gradient
 *   The gradient, one value for each parameter, or NULL.
 *
 * @return int
 *   1 when nothing is missing, each parameter is finite, and each value of the gradient is
 *   from -ADAMW_LARGEST_GRADIENT to ADAMW_LARGEST_GRADIENT; otherwise 0.
 */
int adamw_can_step(const struct adamw_state *state, const double *parameters, const double *gradient);

#endif // ADAMW_H
