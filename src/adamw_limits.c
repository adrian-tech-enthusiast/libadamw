/**
 * @file adamw_limits.c
 * @brief Which settings and which steps are allowed: within these limits, no number of a step can
 *   overflow.
 *
 * - **The settings:** the learning rate is above 0 and at most 1e100, and its product with the
 *   weight decay is below 1.
 * - **A step:** each value of the gradient is at most 1e154 in size, and each parameter is
 *   finite.
 *
 * So every number of a step stays finite, and nothing has to be checked after it:
 *
 * - The corrected second moment is a weighted mean of squared gradients, so it is at
 *   most 1e308. The corrected first moment is one of gradients: at most 1e154.
 * - The corrected first moment is at most 7.28 times the root of the corrected second
 *   one, whatever the gradients are. That is the inequality of Cauchy and Schwarz for
 *   the weights of the two means.
 * - So Adam moves a parameter by at most 7.28 times the learning rate, 7.28e100.
 * - The weight decay only makes a parameter smaller, and 7.28e100 is far less than
 *   half of the last bit of DBL_MAX. So even that parameter stays finite.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include "../include/adamw.h"
#include "adamw_limits.h"
#include "adamw_state.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libadamw needs an int of 32 bits: it counts the values of a block");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libadamw needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
int adamw_internal_settings_are_valid(const struct adamw_settings *settings) {
  double learning_rate = settings->learning_rate;
  double weight_decay = settings->weight_decay;
  int is_learning_rate_valid = learning_rate > 0.0 && learning_rate <= ADAMW_LARGEST_LEARNING_RATE;

  // From 1 on, a step takes all of a parameter away, or turns its sign.
  double decayed_part = learning_rate * weight_decay;
  int is_weight_decay_valid = weight_decay >= 0.0 && decayed_part < 1.0;
  return is_learning_rate_valid != 0 && is_weight_decay_valid != 0;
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

/** {@inheritdoc} */
int adamw_internal_step_is_allowed(const struct adamw_state *state, const double *parameters, const double *gradient) {
  if (state == NULL || parameters == NULL || gradient == NULL) {
    return 0;
  }
  if (!are_within(gradient, state->parameter_count, ADAMW_LARGEST_GRADIENT)) {
    return 0;
  }
  return are_within(parameters, state->parameter_count, DBL_MAX);
}
