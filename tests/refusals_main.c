/**
 * @file refusals_main.c
 * @brief A program that makes every refused call of libadamw, to show that the library
 * itself prints nothing.
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include <allocator_counter.h>
#include "../include/adamw.h"

/**
 * Settings that are accepted.
 */
static const struct adamw_settings accepted_settings = {.learning_rate = 0.1, .weight_decay = 0.01};

/**
 * Settings that are refused, and what is wrong with them.
 */
struct refused_settings {
  /**
   * What the call is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The settings.
   *
   * @var struct adamw_settings settings.
   */
  struct adamw_settings settings;
};

/**
 * Prints whether the library refused a call.
 *
 * The line goes to the standard error, where the messages of a library go too. On
 * the standard output it could be written over one of them, because each stream
 * has its own place in the file.
 *
 * @param const char *name
 *   What the call is.
 * @param int is_refused
 *   1 when it was refused, otherwise 0.
 */
static void print_refusal(const char *name, int is_refused) {
  fprintf(stderr, "%s: %s\n", name, (is_refused == 1) ? "refused" : "accepted");
}

/**
 * Prints whether the library refused to create a state, and frees one that it
 * created.
 *
 * @param const char *name
 *   What the call is.
 * @param struct adamw_state *state
 *   What the call gave.
 */
static void print_creation(const char *name, struct adamw_state *state) {
  print_refusal(name, state == NULL);
  adamw_state_destroy(state);
}

/**
 * Asks for a state with each argument that is refused, and then without memory.
 *
 * @param struct allocator_counter *counter
 *   The counter behind the allocator.
 */
static void refuse_creation(struct allocator_counter *counter) {
  static const struct refused_settings cases[] = {
    {"adamw_state_create() with a learning rate of 0", {.learning_rate = 0.0, .weight_decay = 0.01}},
    {"adamw_state_create() with a learning rate above its limit", {.learning_rate = 1e101, .weight_decay = 0.0}},
    {"adamw_state_create() with a negative weight decay", {.learning_rate = 0.1, .weight_decay = -0.01}},
    {"adamw_state_create() with a weight decay that takes everything", {.learning_rate = 0.5, .weight_decay = 2.0}},
  };
  struct adamw_state *state = adamw_state_create(0, &accepted_settings);
  print_creation("adamw_state_create() for no values", state);
  state = adamw_state_create(2, NULL);
  print_creation("adamw_state_create() without settings", state);
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    state = adamw_state_create(2, &cases[i].settings);
    print_creation(cases[i].name, state);
  }

  // The first allocation fails with all that follow, and then only the last one.
  allocator_counter_fail_from(counter, 1);
  state = adamw_state_create(2, &accepted_settings);
  allocator_counter_fail_none(counter);
  print_creation("adamw_state_create() without any memory", state);
  allocator_counter_fail_once(counter, 3);
  state = adamw_state_create(2, &accepted_settings);
  allocator_counter_fail_none(counter);
  print_creation("adamw_state_create() without memory for the last block", state);
}

/**
 * Calls every other function with each argument that is refused.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when there is no state to call them with.
 */
static int refuse_calls(void) {
  struct adamw_state *state = adamw_state_create(2, &accepted_settings);
  if (state == NULL) {
    return EXIT_FAILURE;
  }
  double parameters[] = {1.0, -2.0};
  const double gradient[] = {0.5, 2.0};
  int status = adamw_step(NULL, parameters, gradient);
  print_refusal("adamw_step() without a state", status);
  status = adamw_step(state, NULL, gradient);
  print_refusal("adamw_step() without parameters", status);
  status = adamw_step(state, parameters, NULL);
  print_refusal("adamw_step() without a gradient", status);
  const double large_gradient[] = {0.5, 1e155};
  status = adamw_step(state, parameters, large_gradient);
  print_refusal("adamw_step() with a gradient above its limit", status);
  double infinite_parameters[] = {INFINITY, -2.0};
  status = adamw_step(state, infinite_parameters, gradient);
  print_refusal("adamw_step() with an infinite parameter", status);
  adamw_state_destroy(state);
  return EXIT_SUCCESS;
}

/**
 * Makes every call that the library must refuse, and prints whether it was
 * refused.
 *
 * The standard error goes where the standard output goes, and what comes there is
 * compared with tests/expected/refusals.txt. So a message of the library is seen,
 * wherever it was printed.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when the test can't start.
 */
int main(void) {
  static struct allocator_counter counter;
  const FILE *errors = freopen("/dev/stdout", "a", stderr);
  if (errors == NULL || allocator_counter_start(&counter, NULL) != 0) {
    return EXIT_FAILURE;
  }
  const struct allocator counting_allocator = allocator_counter_functions(&counter);
  if (allocator_set(&counting_allocator) != 0) {
    return EXIT_FAILURE;
  }
  refuse_creation(&counter);
  return refuse_calls();
}
