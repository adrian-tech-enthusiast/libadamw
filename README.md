# libadamw

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libadamw/actions/workflows/unit-tests.yml) |

A C library with one step of the AdamW optimizer, as in
[Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101). AdamW keeps Adam's moving averages
of the gradient and of its square, with bias correction, and shrinks the weights apart from the
gradient. One optimizer moves all parameters of a model in place, and two runs of the same program
give the same bits.

This library takes the step. For the whole training, with its epochs, its batches and its end, there
is [libtraining](https://github.com/adrian-tech-enthusiast/libtraining), which uses this one.

## Features

- **Close to the paper:** the code names the line of the algorithm that each of its steps follows.
- **Known answers:** the tests compare the step with results of 60 digits, and with a second version
  that is as plain as the paper.
- **Repeatable:** a step draws nothing at random, so two runs of the same build give the same bits.
  Another compiler or another option can change the last ones, such as `-mfma`, which joins a
  product and a sum. So can another C library, whose `pow()` a step calls.
- **A step as a whole, or not at all:** a step that could give an infinite number is refused. It
  changes no parameter of any block and nothing of the optimizer then, and it says which value it
  was.
- **The model fills its list once:** the optimizer gets the parameters and their gradients when it
  is made, as the list of
  [libparameter](https://github.com/adrian-tech-enthusiast/libparameter). A step has no array that a
  program could mix up.
- **The settings of the paper to begin with:** `adamw_default_settings()` gives them, and a program
  changes what it wants to by its name.
- **A training can stop and go on:** a snapshot has everything that the optimizer knows, and the
  next steps are the same, bit for bit.
- **Several threads** can each use an optimizer of their own at the same time, when their lists
  share no parameters. One optimizer is for one thread at a time.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Ilya Loshchilov and Frank Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (ICLR, 2019), algorithm 2 | the step, with the weight decay apart from the gradient, and four of the five settings to begin with | `adamw_step()`, `adamw_default_settings()` |
| Diederik P. Kingma and Jimmy Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (ICLR, 2015), algorithm 1 | the two averages, and their bias correction | `adamw_step()` |

What is different:

- **The weight decay is multiplied by the learning rate:** a step takes
  `learning_rate * weight_decay` of each parameter away. Line 12 of algorithm 2 takes the paper's
  lambda of it away, whatever the learning rate is. So lambda is `learning_rate * weight_decay`
  here.
- **No schedule:** the paper multiplies the whole step by a schedule multiplier. Here, a program
  calls `adamw_set_learning_rate()` between two steps.
- **A weight decay to begin with:** the paper names none. It is 0.01 here, as in PyTorch.

## Requirements

You need a C compiler, such as `gcc` or `clang`. These libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.3.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.3.0) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |
| [libparameter](https://github.com/adrian-tech-enthusiast/libparameter#installation) | [1.0.3](https://github.com/adrian-tech-enthusiast/libparameter/releases/tag/v1.0.3) or later | has the type of the list of parameters, and checks the list |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libadamw doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.2.1](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.2.1) or later | copies numbers, and answers small questions about them |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libadamw/releases). These commands
install version 4.0.1:

1. Download the library and its two headers:

   ```bash
   VERSION=v4.0.1
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libadamw/releases/download/$VERSION/libadamw.so.4 -o /usr/local/lib/libadamw.so.4
   sudo ln -sf libadamw.so.4 /usr/local/lib/libadamw.so
   for header in adamw adamw_status_codes; do
     sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libadamw/$VERSION/include/$header.h -o /usr/local/include/$header.h
   done
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libadamw.so
   ```

To put the library into your program instead, download `libadamw.a` from the same release, and those
of the two libraries that it needs, and link them in this order:

```bash
gcc -o my_program my_program.c libadamw.a libparameter.a liballocator.a -lm
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`. With a
folder of your own, the compiler, the linker and the program that starts have to know it:

```bash
gcc -o my_program my_program.c -I"$PREFIX/include" -L"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -ladamw -lparameter -lallocator -lm
```

## Usage

### Example

It makes one step over a model with two weights and a bias. The weight decay is for the weights
only:

```c
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <adamw.h>

int main(void) {
  double weights[] = {1.0, -2.0};
  double bias[] = {0.25};

  // A backward pass writes these before each step.
  double d_weights[] = {0.5, 2.0};
  double d_bias[] = {-1.0};

  // The list of the model. A library with a model has a function that fills it.
  const struct parameter_block blocks[] = {
    {.name = "weights", .values = weights, .gradient = d_weights, .count = 2, .takes_decay = true},
    {.name = "bias", .values = bias, .gradient = d_bias, .count = 1, .takes_decay = false},
  };
  struct adamw_settings settings = adamw_default_settings();
  settings.learning_rate = 0.1;
  struct adamw *adamw = NULL;
  enum adamw_status status = adamw_create(blocks, 2, &settings, &adamw);
  if (status == ADAMW_OK) {
    status = adamw_step(adamw, NULL);
  }
  adamw_destroy(&adamw);
  if (status != ADAMW_OK) {
    const char *reason = adamw_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    return EXIT_FAILURE;
  }
  printf("the weights after one step: %.6f %.6f\n", weights[0], weights[1]);
  printf("the bias after one step: %.6f\n", bias[0]);
  return EXIT_SUCCESS;
}
```

It prints:

```text
the weights after one step: 0.899000 -2.098000
the bias after one step: 0.350000
```

### Compiling

Save an example as `my_program.c`, and link it with the libraries:

```bash
gcc -o my_program my_program.c -ladamw -lparameter -lallocator -lm
```

## API

Each function is described in [`include/adamw.h`](include/adamw.h).

| Function | What it does |
|---|---|
| `struct adamw_settings adamw_default_settings(void)` | gives the settings to begin with |
| `enum adamw_status adamw_check_settings(const struct adamw_settings *settings)` | tells whether an optimizer takes some settings, and if not, why |
| `enum adamw_status adamw_create(const struct parameter_block *blocks, size_t block_count, const struct adamw_settings *settings, struct adamw **adamw_out)` | makes an optimizer for the parameters of a model, before their first step. It keeps a copy of the list and of the settings |
| `void adamw_destroy(struct adamw **adamw)` | frees an optimizer, and sets your pointer to `NULL` |
| `enum adamw_status adamw_step(struct adamw *adamw, struct adamw_error *error_out)` | takes one step: changes every parameter by its gradient. `error_out` receives which value was refused, or is `NULL` |
| `enum adamw_status adamw_set_learning_rate(struct adamw *adamw, double learning_rate)` | changes the learning rate, from the next step on |
| `enum adamw_status adamw_reset(struct adamw *adamw)` | begins again: the moments and the number of steps are 0 |
| `enum adamw_status adamw_take_snapshot(const struct adamw *adamw, struct adamw_snapshot *snapshot)` | copies the settings, the number of steps and both moments into arrays of yours |
| `enum adamw_status adamw_restore_snapshot(struct adamw *adamw, const struct adamw_snapshot *snapshot)` | puts a snapshot back |

The settings, which `struct adamw_settings` has, and what a step reads:

| What | At the start | Limits |
|---|---|---|
| `learning_rate` | `0.001` | from 0 to `ADAMW_LARGEST_LEARNING_RATE`, `1e100` |
| `weight_decay` | `0.01` | at least 0, and its product with the learning rate is below 1 |
| `beta1` | `0.9` | at least 0, and below 1 |
| `beta2` | `0.999` | at least 0, and below 1 |
| `epsilon` | `1e-8` | finite, and at least `ADAMW_SMALLEST_EPSILON`, `1e-20` |
| each value of the gradient | | from `-ADAMW_LARGEST_GRADIENT` to `ADAMW_LARGEST_GRADIENT`, `1e154` |
| each parameter | | finite |

Within these limits no number of a step can overflow, so every parameter stays finite. This holds
while numbers are rounded to the nearest one, which is the default.

[`include/adamw_status_codes.h`](include/adamw_status_codes.h) has every status, and
`adamw_status_text()`, which gives the sentence for one:

| Status | When |
|---|---|
| `ADAMW_OK` | it is done |
| `ADAMW_BAD_ARGUMENT` | a pointer is `NULL`, or the two arrays of a snapshot share memory |
| `ADAMW_NO_MEMORY` | there is no memory for the moments |
| `ADAMW_BAD_LEARNING_RATE`, `ADAMW_BAD_WEIGHT_DECAY`, `ADAMW_BAD_BETA`, `ADAMW_BAD_EPSILON` | a setting is outside its limits |
| `ADAMW_BAD_LIST` | the list isn't complete, a block has no gradient, or a gradient shares memory with parameters or with another gradient |
| `ADAMW_NOT_FINITE` | a parameter, a value of the gradient or a moment of a snapshot is NaN or infinite |
| `ADAMW_TOO_LARGE` | a value of the gradient is above its limit |
| `ADAMW_WRONG_FORM` | a snapshot has another number of values, or numbers that no steps can have left behind |

The parameters and their gradients belong to the model, and have to stay where they are as long as
the optimizer is used. The optimizer holds everything else that it needs from one step to the next.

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

The library has five parts, one file each in `src/`:

| File | Its part |
|---|---|
| `status_codes.c` | the sentence for each status |
| `settings.c` | which settings are allowed, and why no number can overflow within these limits |
| `adamw.c` | the life of an optimizer: its start, its end, and a new beginning |
| `step.c` | the step, in the order of the paper's lines |
| `snapshot.c` | a training that is stopped, and goes on later |

`state.h` has what an optimizer keeps from one step to the next: its list, its settings, the number
of its steps, and two moments for each parameter.

This is the way of `adamw_step()`:

1. It looks at each parameter and at each value of the gradient, in all blocks. When one is refused,
   nothing has changed yet.
2. It counts the step, and both moments of each parameter take the gradient.
3. It corrects the moments, and moves each parameter by them and by the weight decay.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 3.2.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> libadamw by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/libadamw

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
