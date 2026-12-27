/**
 * @file adamw.c
 * @brief The AdamW step: algorithm 2 of Loshchilov and Hutter, line by line.
 *
 * adamw.h has the formulas and the papers. The lines that the comments name are those
 * of that algorithm.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <allocator.h>
#include "../include/adamw.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libadamw needs an int of 32 bits: it counts the values of a block");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libadamw needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * Tell whether a number is finite and above 0.
 *
 * @param double value
 *   The number.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int is_finite_positive(double value) {
  return isfinite(value) && value > 0.0;
}

/**
 * Tell whether a number is finite and not negative.
 *
 * @param double value
 *   The number.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int is_finite_non_negative(double value) {
  return isfinite(value) && value >= 0.0;
}

/**
 * Allocate an array of zeros.
 *
 * @param int count
 *   How many values it holds, at least 1.
 *
 * @return double*
 *   The array, which allocator_free() frees, or NULL when the memory is missing.
 */
static double *allocate_zeros(int count) {
  double *values = allocator_allocate((size_t)count, sizeof(double));
  if (values == NULL) {
    return NULL;
  }
  for (int i = 0; i < count; i++) {
    values[i] = 0.0;
  }
  return values;
}

/** {@inheritdoc} */
struct adamw_state *adamw_state_create(int parameter_count, double learning_rate, double weight_decay) {
  if (parameter_count < 1 || !is_finite_positive(learning_rate) || !is_finite_non_negative(weight_decay)) {
    return NULL;
  }
  struct adamw_state *state = allocator_allocate(1, sizeof(*state));
  if (state == NULL) {
    return NULL;
  }
  state->parameter_count = parameter_count;
  state->learning_rate = learning_rate;
  state->weight_decay = weight_decay;
  state->step_count = 0;
  state->first_moment = allocate_zeros(parameter_count);
  state->second_moment = allocate_zeros(parameter_count);
  if (state->first_moment == NULL || state->second_moment == NULL) {
    adamw_state_destroy(state);
    return NULL;
  }
  return state;
}

/** {@inheritdoc} */
void adamw_state_destroy(struct adamw_state *state) {
  if (state == NULL) {
    return;
  }
  allocator_free(state->first_moment);
  allocator_free(state->second_moment);
  allocator_free(state);
}

/**
 * Give the first moment after a gradient, the moving average of the gradients
 * (line 7): m_t = beta1 * m_(t-1) + (1 - beta1) * g.
 *
 * @param double moment
 *   The moment before, m_(t-1).
 * @param double gradient
 *   The gradient, g.
 *
 * @return double
 *   The new moment, m_t.
 */
static double next_first_moment(double moment, double gradient) {
  double gradient_weight = 1.0 - ADAMW_BETA1;
  double old_part = ADAMW_BETA1 * moment;
  double new_part = gradient_weight * gradient;
  return old_part + new_part;
}

/**
 * Give the second moment after a gradient, the moving average of the squared
 * gradients (line 8): v_t = beta2 * v_(t-1) + (1 - beta2) * g * g.
 *
 * @param double moment
 *   The moment before, v_(t-1).
 * @param double gradient
 *   The gradient, g.
 *
 * @return double
 *   The new moment, v_t.
 */
static double next_second_moment(double moment, double gradient) {
  double gradient_weight = 1.0 - ADAMW_BETA2;
  double squared_gradient = gradient * gradient;
  double old_part = ADAMW_BETA2 * moment;
  double new_part = gradient_weight * squared_gradient;
  return old_part + new_part;
}

/**
 * Add the gradient of a step to both moments of every parameter.
 *
 * @param struct adamw_state *state
 *   The state.
 * @param const double *gradient
 *   The gradient, one value for each parameter.
 */
static void adamw_state_update_moments(struct adamw_state *state, const double *gradient) {
  for (int i = 0; i < state->parameter_count; i++) {
    state->first_moment[i] = next_first_moment(state->first_moment[i], gradient[i]);
    state->second_moment[i] = next_second_moment(state->second_moment[i], gradient[i]);
  }
}

/**
 * Give the correction of a moment, 1 - beta^t (lines 9 and 10). Both moments start at 0,
 * so the first ones are too small, and the division by this number repairs it.
 *
 * @param double beta
 *   The beta of the moment.
 * @param int64_t step_count
 *   The number of steps with this one, t.
 *
 * @return double
 *   The number to divide by.
 */
static double bias_correction(double beta, int64_t step_count) {
  double remaining_weight = pow(beta, (double)step_count);
  return 1.0 - remaining_weight;
}

/**
 * Give the way that Adam moves a parameter (line 12):
 * learning_rate * m_hat / (sqrt(v_hat) + epsilon).
 *
 * @param double learning_rate
 *   The learning rate.
 * @param double first_moment
 *   The corrected first moment, m_hat.
 * @param double second_moment
 *   The corrected second moment, v_hat.
 *
 * @return double
 *   What the parameter loses.
 */
static double adam_step(double learning_rate, double first_moment, double second_moment) {
  double root = sqrt(second_moment);
  double divisor = root + ADAMW_EPSILON;
  double scaled_moment = learning_rate * first_moment;
  return scaled_moment / divisor;
}

/**
 * Move every parameter (line 12): shrink it by the weight decay, and then take the step
 * of Adam away.
 *
 * @param const struct adamw_state *state
 *   The state, with the moments and the number of this step.
 * @param double *parameters
 *   The parameters.
 */
static void adamw_state_move_parameters(const struct adamw_state *state, double *parameters) {
  double decayed_part = state->learning_rate * state->weight_decay;
  double decay_factor = 1.0 - decayed_part;
  double first_correction = bias_correction(ADAMW_BETA1, state->step_count);
  double second_correction = bias_correction(ADAMW_BETA2, state->step_count);
  for (int i = 0; i < state->parameter_count; i++) {
    double first_moment = state->first_moment[i] / first_correction;
    double second_moment = state->second_moment[i] / second_correction;
    double decayed_parameter = parameters[i] * decay_factor;
    parameters[i] = decayed_parameter - adam_step(state->learning_rate, first_moment, second_moment);
  }
}

/** {@inheritdoc} */
int adamw_step(struct adamw_state *state, double *parameters, const double *gradient) {
  if (state == NULL || parameters == NULL || gradient == NULL) {
    return 1;
  }
  state->step_count = state->step_count + 1;
  adamw_state_update_moments(state, gradient);
  adamw_state_move_parameters(state, parameters);
  return 0;
}
