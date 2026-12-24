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

/** {@inheritdoc} */
struct adamw_state *adamw_state_create(int parameter_count, double learning_rate, double weight_decay) {
  // Validate the arguments: a block holds a positive number of values, the
  // learning rate must be positive, and the weight decay must not be
  // negative. A comparison lets "not a number" through, so isfinite() is asked
  // first.
  if (parameter_count <= 0) {
    return NULL;
  }
  if (!isfinite(learning_rate) || learning_rate <= 0.0) {
    return NULL;
  }
  if (!isfinite(weight_decay) || weight_decay < 0.0) {
    return NULL;
  }

  // Allocate the state object.
  struct adamw_state *state = allocator_allocate(1, sizeof(*state));
  if (state == NULL) {
    return NULL;
  }

  // Allocate the first and the second moment. The allocator refuses a size that
  // no size_t can hold.
  size_t moment_count = (size_t)parameter_count;
  state->first_moment = allocator_allocate(moment_count, sizeof(double));
  state->second_moment = allocator_allocate(moment_count, sizeof(double));
  if (state->first_moment == NULL || state->second_moment == NULL) {
    adamw_state_destroy(state);
    return NULL;
  }

  // Init the state's properties: the block's size and hyperparameters, the
  // step counter at zero, and the two moments at zero, the moments' start.
  state->parameter_count = parameter_count;
  state->learning_rate = learning_rate;
  state->weight_decay = weight_decay;
  state->step_count = 0;
  for (int i = 0; i < parameter_count; i++) {
    state->first_moment[i] = 0.0;
    state->second_moment[i] = 0.0;
  }

  // The state is ready.
  return state;
}

/** {@inheritdoc} */
void adamw_state_destroy(struct adamw_state *state) {
  // Nothing to free for a NULL pointer.
  if (state == NULL) {
    return;
  }

  // Free the children first, then the struct itself.
  allocator_free(state->first_moment);
  state->first_moment = NULL;
  allocator_free(state->second_moment);
  state->second_moment = NULL;
  allocator_free(state);
}

/** {@inheritdoc} */
int adamw_step(struct adamw_state *state, double *parameters, const double *gradient) {
  // Validate the pointers.
  if (state == NULL || parameters == NULL || gradient == NULL) {
    return 1;
  }

  // The step number of this call, counted from one. The lines named below are
  // those of algorithm 2 of Loshchilov and Hutter; this is line 4.
  state->step_count = state->step_count + 1;
  double step_number = (double)state->step_count;

  // The bias corrections of the two moments, 1 - beta^t: they divide the
  // moments, which start at zero, back up to the gradient's scale.
  double first_bias_correction = 1.0 - pow(ADAMW_BETA1, step_number);
  double second_bias_correction = 1.0 - pow(ADAMW_BETA2, step_number);

  // The weights the gradient joins the moments with, and the decay's factor:
  // the parameters shrink toward zero by it at every step.
  double first_gradient_weight = 1.0 - ADAMW_BETA1;
  double second_gradient_weight = 1.0 - ADAMW_BETA2;
  double decay_factor = 1.0 - state->learning_rate * state->weight_decay;

  // Update every value of the block.
  for (int i = 0; i < state->parameter_count; i++) {
    double gradient_value = gradient[i];

    // Line 7, the first moment: m_t = beta1 * m_(t-1) + (1 - beta1) * g.
    double first_moment = state->first_moment[i];
    double first_moment_carry = ADAMW_BETA1 * first_moment;
    double first_gradient_part = first_gradient_weight * gradient_value;
    first_moment = first_moment_carry + first_gradient_part;
    state->first_moment[i] = first_moment;

    // Line 8, the second moment: v_t = beta2 * v_(t-1) + (1 - beta2) * g * g.
    double squared_gradient = gradient_value * gradient_value;
    double second_moment = state->second_moment[i];
    double second_moment_carry = ADAMW_BETA2 * second_moment;
    double second_gradient_part = second_gradient_weight * squared_gradient;
    second_moment = second_moment_carry + second_gradient_part;
    state->second_moment[i] = second_moment;

    // Lines 9 and 10, the bias-corrected moments: m_hat = m_t / (1 - beta1^t)
    // and v_hat = v_t / (1 - beta2^t).
    double first_moment_corrected = first_moment / first_bias_correction;
    double second_moment_corrected = second_moment / second_bias_correction;

    // Line 12, the Adam step: learning_rate * m_hat / (sqrt(v_hat) + epsilon).
    double corrected_root = sqrt(second_moment_corrected);
    double step_divisor = corrected_root + ADAMW_EPSILON;
    double learning_rate_times_moment = state->learning_rate * first_moment_corrected;
    double adam_step = learning_rate_times_moment / step_divisor;

    // Line 12 again: the decoupled weight decay, then the Adam step, one after
    // the other.
    double decayed_parameter = parameters[i] * decay_factor;
    parameters[i] = decayed_parameter - adam_step;
  }

  // The step is done.
  return 0;
}
