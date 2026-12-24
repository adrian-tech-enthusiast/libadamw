/**
 * @file adamw.h
 * @brief One step of the AdamW optimizer, over a flat array of parameters.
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

#include <stdint.h>

/**
 * AdamW optimizer state structure definition.
 *
 * The state of the AdamW update over one parameter block: the block's size
 * and hyperparameters, the step counter that drives the bias correction, and
 * the two moments the update carries from step to step.
 *
 * One step, per parameter value theta with the summed gradient g, at the
 * step t (counted from one):
 *
 * Formula: m_t = beta1 * m_(t-1) + (1 - beta1) * g
 * Formula: v_t = beta2 * v_(t-1) + (1 - beta2) * g * g
 * Formula: m_hat = m_t / (1 - beta1^t)
 * Formula: v_hat = v_t / (1 - beta2^t)
 * Formula: theta = theta * (1 - learning_rate * weight_decay)
 * Formula: theta = theta - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
 *
 * where beta1, beta2 and epsilon are the named constants below. The weight
 * decay is decoupled: it shrinks the parameters directly, it is not added to
 * the gradient, which is what separates AdamW from Adam with an L2 penalty.
 *
 * The first four formulas are lines 7 to 10 of algorithm 2 of Loshchilov and
 * Hutter, and the last two are its line 12. The paper takes lambda * theta away
 * there, so its lambda is learning_rate * weight_decay here. Its schedule
 * multiplier is always 1.
 *
 * The caller keeps one state per parameter block, created with the block's
 * size, its learning rate and its weight decay, and steps each block with
 * its own state.
 *
 * The state owns its two moments; adamw_state_destroy releases
 * both. The parameters are the caller's: the step updates them in place.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov and Hutter, 2019, algorithm 2.
 * @see https://arxiv.org/abs/1412.6980
 *   Kingma and Ba, 2015, algorithm 1.
 */
struct adamw_state {

  /**
   * The number of parameter values in the stepped block.
   *
   * @var int parameter_count.
   */
  int parameter_count;

  /**
   * The learning rate of every step, set at create.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weight decay of the block, set at create: the parameters shrink
   * toward zero by (1 - learning_rate * weight_decay) at every step. A
   * block that is not decayed passes 0.
   *
   * @var double weight_decay.
   */
  double weight_decay;

  /**
   * The number of steps taken so far, counted from one: the first step
   * leaves it at 1. It drives the bias correction.
   *
   * @var int64_t step_count.
   */
  int64_t step_count;

  /**
   * The first moment, one value per parameter: the moving average of the
   * gradient.
   *
   * @var double *first_moment.
   */
  double *first_moment;

  /**
   * The second moment, one value per parameter: the moving average of the
   * squared gradient.
   *
   * @var double *second_moment.
   */
  double *second_moment;
};

/**
 * The beta1 of the first moment, the moving average's decay of the gradient.
 *
 * It is 0.9, as in line 1 of algorithm 2 of Loshchilov and Hutter.
 */
#define ADAMW_BETA1 0.9

/**
 * The beta2 of the second moment, the moving average's decay of the squared
 * gradient.
 *
 * It is 0.999, as in line 1 of algorithm 2 of Loshchilov and Hutter.
 */
#define ADAMW_BETA2 0.999

/**
 * The epsilon of the Adam step, named here and used by the step.
 *
 * It keeps the divisor sqrt(v_hat) + epsilon away from zero. It is 1e-8, as in
 * line 1 of algorithm 2 of Loshchilov and Hutter.
 */
#define ADAMW_EPSILON 1e-8

/**
 * Create a new AdamW state over one parameter block.
 *
 * The two moments start at zero, the standard initialization, and the step
 * counter at zero.
 *
 * @param int parameter_count
 *   The number of parameter values in the block; the stepped block, its
 *   summed gradient and the state's moments all hold this many values.
 * @param double learning_rate
 *   The learning rate of every step; must be finite and positive.
 * @param double weight_decay
 *   The weight decay of the block; must be finite and not negative. A block
 *   that is not decayed passes 0.
 *
 * @return struct adamw_state*
 *   The new state, which adamw_state_destroy() frees. NULL for a parameter count
 *   below 1, for a learning rate that is not finite and positive, for a weight
 *   decay that is negative or not finite, or when the memory is missing.
 */
struct adamw_state *adamw_state_create(int parameter_count, double learning_rate, double weight_decay);

/**
 * Free the memory associated to an AdamW state.
 *
 * NULL-safe: destroying a NULL pointer does nothing.
 *
 * @param struct adamw_state *state
 *   The state to free; NULL is allowed.
 */
void adamw_state_destroy(struct adamw_state *state);

/**
 * One AdamW step over a parameter block and its summed gradient.
 *
 * The state must be the one created for this block, and the parameters and
 * the gradient must hold parameter_count values each. The step updates the
 * state's two moments with the gradient, bias-corrects them with the step
 * count, shrinks the parameters by the block's weight decay, and takes the
 * Adam step; the formulas are in the state's doc, step by step. The update
 * draws nothing: the same inputs always give the same output.
 *
 * @param struct adamw_state *state
 *   The state of the block, created for its parameter_count values.
 * @param double *parameters
 *   The block's parameters, parameter_count values; updated in place.
 * @param const double *gradient
 *   The block's summed gradient, parameter_count values.
 *
 * @return int
 *   0 on success, 1 when one of the three pointers is NULL. Nothing changes then.
 *
 * @see adamw_state_create
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov and Hutter, 2019, algorithm 2, lines 4 to 12.
 */
int adamw_step(struct adamw_state *state, double *parameters, const double *gradient);

#endif // ADAMW_H
