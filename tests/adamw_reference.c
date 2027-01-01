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
 * @file adamw_reference.c
 * @brief A second AdamW step, as plain as the paper writes it, to compare the library with.
 */

#include <math.h>
#include <stddef.h>
#include "adamw_reference.h"

/** {@inheritdoc} */
void adamw_reference_step(struct adamw_reference *reference, double *parameters, const double *gradient) {
  reference->step_count = reference->step_count + 1;
  double t = (double)reference->step_count;
  double alpha = reference->settings.learning_rate;
  double lambda = alpha * reference->settings.weight_decay;
  double beta1 = reference->settings.beta1;
  double beta2 = reference->settings.beta2;
  for (size_t i = 0; i < REFERENCE_SIZE; i++) {
    double g = gradient[i];
    double m = beta1 * reference->first_moment[i] + (1.0 - beta1) * g;
    double v = beta2 * reference->second_moment[i] + (1.0 - beta2) * g * g;
    double m_hat = m / (1.0 - pow(beta1, t));
    double v_hat = v / (1.0 - pow(beta2, t));
    double theta = parameters[i];
    parameters[i] = theta - (alpha * m_hat / (sqrt(v_hat) + reference->settings.epsilon) + lambda * theta);
    reference->first_moment[i] = m;
    reference->second_moment[i] = v;
  }
}
