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
#include "adamw_state.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libadamw needs an int of 32 bits: it counts the values of a block");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libadamw needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * Tell whether both settings are within their limits, each alone and together.
 *
 * @param const struct adamw_settings *settings
 *   The settings.
 *
 * @return int
 *   1 when they are, otherwise 0; a NaN never is.
 */
static int adamw_settings_are_valid(const struct adamw_settings *settings) {
  double learning_rate = settings->learning_rate;
  double weight_decay = settings->weight_decay;
  int is_learning_rate_valid = learning_rate > 0.0 && learning_rate <= ADAMW_LARGEST_LEARNING_RATE;

  // From 1 on, a step takes all of a parameter away, or turns its sign.
  double decayed_part = learning_rate * weight_decay;
  int is_weight_decay_valid = weight_decay >= 0.0 && decayed_part < 1.0;
  return is_learning_rate_valid && is_weight_decay_valid;
}

/** {@inheritdoc} */
struct adamw_state *adamw_state_create(int parameter_count, const struct adamw_settings *settings) {
  if (parameter_count < 1 || settings == NULL || !adamw_settings_are_valid(settings)) {
    return NULL;
  }
  struct adamw_state *state = allocator_allocate(1, sizeof(*state));
  if (state == NULL) {
    return NULL;
  }
  state->parameter_count = parameter_count;
  state->settings = *settings;
  state->step_count = 0;
  state->first_moment = allocator_allocate_zeroed((size_t)parameter_count, sizeof(double));
  state->second_moment = allocator_allocate_zeroed((size_t)parameter_count, sizeof(double));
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
  double learning_rate = state->settings.learning_rate;
  double decayed_part = learning_rate * state->settings.weight_decay;
  double decay_factor = 1.0 - decayed_part;
  double first_correction = bias_correction(ADAMW_BETA1, state->step_count);
  double second_correction = bias_correction(ADAMW_BETA2, state->step_count);
  for (int i = 0; i < state->parameter_count; i++) {
    double first_moment = state->first_moment[i] / first_correction;
    double second_moment = state->second_moment[i] / second_correction;
    double decayed_parameter = parameters[i] * decay_factor;
    parameters[i] = decayed_parameter - adam_step(learning_rate, first_moment, second_moment);
  }
}

/**
 * Tell whether a value is from -limit to limit.
 *
 * @param double value
 *   The value.
 * @param double limit
 *   The largest size that is allowed.
 *
 * @return int
 *   1 when it is, otherwise 0; a NaN never is.
 */
static int is_within(double value, double limit) {
  double size = fabs(value);
  return size <= limit;
}

/**
 * Tell whether every value of an array is from -limit to limit.
 *
 * @param const double *values
 *   The values.
 * @param int count
 *   How many there are.
 * @param double limit
 *   The largest size that is allowed.
 *
 * @return int
 *   1 when every value is, otherwise 0.
 */
static int are_within(const double *values, int count, double limit) {
  for (int i = 0; i < count; i++) {
    if (!is_within(values[i], limit)) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether a step can be taken. With the limits that it asks, and with those of
 * the settings, no number inside a step can overflow, so nothing has to be checked
 * after it:
 *
 * - The corrected second moment is a weighted mean of squared gradients, so it is at
 *   most 1e308. The corrected first moment is one of gradients: at most 1e154.
 * - The corrected first moment is at most 7.28 times the root of the corrected second
 *   one, whatever the gradients are. That is the inequality of Cauchy and Schwarz for
 *   the weights of the two means.
 * - So Adam moves a parameter by at most 7.28 times the learning rate, 7.28e100.
 * - The weight decay only makes a parameter smaller, and 7.28e100 is far less than
 *   half of the last bit of DBL_MAX. So even that parameter stays finite.
 *
 * @param const struct adamw_state *state
 *   The state, or NULL.
 * @param const double *parameters
 *   The parameters, or NULL.
 * @param const double *gradient
 *   The gradient, or NULL.
 *
 * @return int
 *   1 when it can, otherwise 0.
 */
static int adamw_step_is_allowed(const struct adamw_state *state, const double *parameters, const double *gradient) {
  if (state == NULL || parameters == NULL || gradient == NULL) {
    return 0;
  }
  if (!are_within(gradient, state->parameter_count, ADAMW_LARGEST_GRADIENT)) {
    return 0;
  }
  return are_within(parameters, state->parameter_count, DBL_MAX);
}

/** {@inheritdoc} */
int adamw_step(struct adamw_state *state, double *parameters, const double *gradient) {
  if (!adamw_step_is_allowed(state, parameters, gradient)) {
    return 1;
  }
  state->step_count = state->step_count + 1;

  // The moments take the whole gradient before the first parameter changes, because
  // both may be one array.
  adamw_state_update_moments(state, gradient);
  adamw_state_move_parameters(state, parameters);
  return 0;
}
