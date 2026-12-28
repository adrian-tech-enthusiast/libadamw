# libadamw

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libadamw/actions/workflows/unit-tests.yml) |

A C library with one step of the AdamW optimizer, as in
[Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101). AdamW keeps Adam's moving averages
of the gradient and of its square, with bias correction, and shrinks the weights apart from the
gradient. A step updates a flat array of parameters in place, and two runs of the same program give
the same bits.

## Features

- **Close to the paper:** the code names the line of the algorithm that each of its steps follows.
- **Known answers:** the tests compare the step with results of 60 digits, and with a second version
  that is as plain as the paper.
- **Repeatable:** a step draws nothing at random, so two runs of the same build give the same bits.
  Another compiler or another option can change the last ones, such as `-mfma`, which joins a
  product and a sum. So can another C library, whose `pow()` a step calls.
- **A step as a whole, or not at all:** a step that could give an infinite number is refused, and a
  refused step changes neither the parameters nor the state. `adamw_can_step()` asks before, so that
  the blocks of a larger model can step together or not at all.
- **Flat arrays:** `adamw_step()` takes an array of parameters and an array of gradients of the same
  length.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Ilya Loshchilov and Frank Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (ICLR, 2019), algorithm 2 | the step, with the weight decay apart from the gradient, and the three constants | `adamw_step()` |
| Diederik P. Kingma and Jimmy Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (ICLR, 2015), algorithm 1 | the two averages, and their bias correction | `adamw_step()` |

What is different:

- **The weight decay is multiplied by the learning rate:** a step takes
  `learning_rate * weight_decay` of each parameter away. Line 12 of algorithm 2 takes the paper's
  lambda of it away, whatever the learning rate is. So lambda is `learning_rate * weight_decay`
  here.
- **No schedule:** the paper multiplies the whole step by a schedule multiplier. Here it
  is always 1.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [3.2.1](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v3.2.1) or later | gives the memory, and lets your program replace where it comes from |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libadamw doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.5.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.5.0) or later | answers small questions about numbers |

The tests also need [libtest](https://github.com/adrian-tech-enthusiast/libtest), which the same
script fetches.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libadamw/releases). These commands
install version 3.0.3:

1. Download the library and its header:

   ```bash
   VERSION=v3.0.3
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libadamw/releases/download/$VERSION/libadamw.so -o /usr/local/lib/libadamw.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libadamw/$VERSION/include/adamw.h -o /usr/local/include/adamw.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libadamw.so
   ```

To put the library into your program instead, download `libadamw.a` from the same release, and
`liballocator.a` from the one of liballocator, and link them in this order:

```bash
gcc -o my_program my_program.c libadamw.a liballocator.a -lm
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`.

## Usage

### Example

It makes one step over two parameters:

```c
#include <stdio.h>
#include <stdlib.h>
#include <adamw.h>

int main(void) {
  // A 2-value parameter block, a learning rate of 0.1 and a weight decay of
  // 0.01. The state holds the two moments, zero to start.
  const struct adamw_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01};
  struct adamw_state *state = adamw_state_create(2, &settings);
  if (state == NULL) {
    fprintf(stderr, "Failed to create the AdamW state.\n");
    return EXIT_FAILURE;
  }

  // The parameters and the gradient of one step.
  double parameters[] = {1.0, -2.0};
  const double gradient[] = {0.5, 2.0};

  // One AdamW step: the moments, the bias correction, the decoupled weight
  // decay and the Adam step, all applied to parameters in place.
  if (adamw_step(state, parameters, gradient) != 0) {
    fprintf(stderr, "The AdamW step failed.\n");
    adamw_state_destroy(state);
    return EXIT_FAILURE;
  }
  printf("after one step: %.6f %.6f\n", parameters[0], parameters[1]);

  adamw_state_destroy(state);
  return EXIT_SUCCESS;
}
```

It prints:

```text
after one step: 0.899000 -2.098000
```

### Compiling

Save an example as `my_program.c`, and link it with both libraries:

```bash
gcc -o my_program my_program.c -ladamw -lallocator -lm
```

## API

Each function is described in [`include/adamw.h`](include/adamw.h).

| Function | What it does |
|---|---|
| `struct adamw_state* adamw_state_create(int parameter_count, const struct adamw_settings *settings)` | Creates the state of a block of `parameter_count` parameters, before its first step. Gives `NULL` for a count below 1, without settings, for settings outside their limits, and when the memory is missing. |
| `void adamw_state_destroy(struct adamw_state *state)` | Frees a state; `NULL` does nothing. |
| `int adamw_step(struct adamw_state *state, double *parameters, const double *gradient)` | Takes one step over `parameters` in place, and returns 0. Returns 1 and changes nothing for a `NULL` pointer, and for a parameter or a gradient outside its limits. |
| `int adamw_can_step(const struct adamw_state *state, const double *parameters, const double *gradient)` | Tells whether `adamw_step()` would take this step: 1 when it would, otherwise 0. It changes nothing. |

A block has two settings, in `struct adamw_settings`: `double learning_rate` and
`double weight_decay`. The state keeps a copy of them.

| What | Limits |
|---|---|
| the learning rate | above 0, and at most `ADAMW_LARGEST_LEARNING_RATE`, `1e100` |
| the weight decay | at least 0, and its product with the learning rate is below 1 |
| each value of the gradient | from `-ADAMW_LARGEST_GRADIENT` to `ADAMW_LARGEST_GRADIENT`, `1e154` |
| each parameter | finite |

Within these limits no number of a step can overflow, so every parameter stays finite. This holds
while numbers are rounded to the nearest one, which is the default.

A model often has several blocks, each with a state of its own. When one of them refuses its step
after another one has moved, the model is half old and half new. So ask `adamw_can_step()` for each
block first, and step only when every answer is 1.

The named constants: `ADAMW_BETA1` is `0.9`, `ADAMW_BETA2` is `0.999` and `ADAMW_EPSILON` is `1e-8`,
as in line 1 of algorithm 2.

The parameters are the caller's, and the state holds everything else that a block needs from one
step to the next. The parameters and the gradient may be one array.

One step, per parameter value `theta` with the gradient `g`, at the step `t` (counted from one):

```text
m_t   = beta1 * m_(t-1) + (1 - beta1) * g
v_t   = beta2 * v_(t-1) + (1 - beta2) * g * g
m_hat = m_t / (1 - beta1^t)
v_hat = v_t / (1 - beta2^t)
theta = theta * (1 - learning_rate * weight_decay)
theta = theta - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
```

## How it is built

The library has three parts, one file each in `src/`. Each file calls only those above it in this
table:

| File | Its part |
|---|---|
| `adamw_limits.c` | which settings and which steps are allowed, and why no number can overflow within these limits |
| `adamw_state.c` | what a block keeps from one step to the next: its settings, the number of its steps, and two moments for each parameter |
| `adamw_step.c` | the step, in the order of the paper's lines |

This is the way of `adamw_step()`:

1. It asks `adamw_limits.c` whether the step is allowed. When it isn't, nothing has changed yet.
2. It counts the step, and both moments of each parameter take the gradient.
3. It corrects the moments, and moves each parameter by them and by the weight decay.

## From version 2 to version 3

| Version 2 | Version 3 |
|---|---|
| `adamw_state_create(count, learning_rate, weight_decay)` | `adamw_state_create(count, &settings)`; the compiler reports each old call |
| The fields of `struct adamw_state` were public | They aren't any more; the compiler reports each use |
| A learning rate above `1e100`, or a product of 1 or more of the learning rate and the weight decay, gave a state | `adamw_state_create()` gives `NULL` |
| A step with a gradient above `1e154` in size, or with a parameter that isn't finite, returned 0 | It returns 1 and changes nothing: look at the status |
| With a gradient that starts before the parameters in the same memory, a step took parameters that it had just changed for gradients | It takes the gradient that was there before the call |

A step that is in none of these rows gives the same bits as in version 2.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

## License

This library is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
