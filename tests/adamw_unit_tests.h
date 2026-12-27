/**
 * @file adamw_unit_tests.h
 * @brief The unit tests of a state's start and of the numbers that a step gives.
 */

#ifndef ADAMW_UNIT_TESTS_H
#define ADAMW_UNIT_TESTS_H

/**
 * Runs the unit tests of the AdamW optimizer.
 *
 * The tests cover the create validation and the moments' start at zero, the
 * steps with hand-computed known answers (two steps from zero moments, and a
 * weight-decay-only run), the zero-gradient boundary, the determinism of the
 * update (two independent runs give bit-identical output), and the
 * validation of the arguments.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
int run_adamw_unit_tests(void);

#endif // ADAMW_UNIT_TESTS_H
