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
#include "adamw_reference.h"

/** {@inheritdoc} */
void adamw_reference_step(struct adamw_reference *reference, double *parameters, const double *gradient) {
  reference->step_count = reference->step_count + 1;
  double t = reference->step_count;
  double alpha = reference->settings.learning_rate;
  double lambda = alpha * reference->settings.weight_decay;
  for (int i = 0; i < REFERENCE_SIZE; i++) {
    double g = gradient[i];
    double m = ADAMW_BETA1 * reference->first_moment[i] + (1.0 - ADAMW_BETA1) * g;
    double v = ADAMW_BETA2 * reference->second_moment[i] + (1.0 - ADAMW_BETA2) * g * g;
    double m_hat = m / (1.0 - pow(ADAMW_BETA1, t));
    double v_hat = v / (1.0 - pow(ADAMW_BETA2, t));
    double theta = parameters[i];
    parameters[i] = theta - (alpha * m_hat / (sqrt(v_hat) + ADAMW_EPSILON) + lambda * theta);
    reference->first_moment[i] = m;
    reference->second_moment[i] = v;
  }
}
