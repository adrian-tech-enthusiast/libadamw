## libadamw: A Small C Library for the AdamW Optimizer.

`libadamw` gives a training loop an optimizer step with known values. AdamW
(Loshchilov and Hutter, 2019) keeps Adam's moving averages of the gradient and
of its square, with bias correction, and decays the weights apart from the
gradient: the decay shrinks the parameters directly, it is not added to the
gradient, which is what separates AdamW from Adam with an L2 penalty. One step
updates a flat array of parameters in place, and the same inputs always give the
same output.

### Key Features

- **AdamW, decoupled weight decay**: the moments, the bias correction and the
  decoupled decay follow the published algorithm, step by step (see API).
- **Known values**: the update is pinned by hand-computed known answers in the
  tests, so the arithmetic is exact and reproducible on every machine.
- **Deterministic**: a step draws nothing; two runs over the same parameters and
  the same gradient sequence give bit-identical output.
- **Flat arrays**: `adamw_step` takes a flat array of parameters and a flat array
  of gradients of the same length; no tensor or matrix type to learn.

### Prerequisites

Ensure you have a C compiler installed on your system, such as `gcc` or `clang`.

### Installation

To make sure you obtain the most updated stable version of the
[shared library](https://en.wikipedia.org/wiki/Library_(computing)#Shared_libraries)
(a .so in Unix/Linux), download it from its
[official GitHub repository](https://github.com/adrian-tech-enthusiast/libadamw).

First, confirm the latest version available in its
[releases page](https://github.com/adrian-tech-enthusiast/libadamw/releases). At
the time of this writing, the most current stable version is `1.0.0`, the first
release.

1. The following command will download the `1.0.0` release and save the shared
   library file at /usr/local/lib/libadamw.so, which will make this library
   globally accessible to clients:

    ```bash
    sudo curl -L "https://github.com/adrian-tech-enthusiast/libadamw/releases/download/v1.0.0/libadamw.so" -o /usr/local/lib/libadamw.so
    ```

2. Next, we need to tell the loader it is available for use, so let us update
   the cache, invoking the `ldconfig` utility, which configures the system's
   dynamic loader. This configuration ensures that the loader will find the
   newly published library:

    ```bash
    sudo ldconfig;
    ```

   That should create a link to our shared library and update the cache so it
   is available for immediate use. To verify you can run:

    ```bash
    ldconfig -p | grep adamw
    ```

3. Copy the library header file (`adamw.h`) to where it can be included in one
   of the C compiler's search paths. Typical locations are `/usr/include` and
   `/usr/local/include`:

    ```bash
    sudo curl -L "https://raw.githubusercontent.com/adrian-tech-enthusiast/libadamw/v1.0.0/include/adamw.h" -o /usr/local/include/adamw.h;
    ```

   This allows the library header file to be included in your C project as
   follows:

    ```c
    #include <adamw.h> /* libadamw functions */
    ```

   Without this `#include`, the compiler would complain about missing
   declarations for the functions libadamw provides.

4. Finally, in order to compile your code with the library, add the link flag
   to the library during the compilation of your C project:

    ```bash
    gcc -o my_program my_program.c -ladamw
    ```

The release also attaches the static library `libadamw.a`, built for the same
portable CPU target; link it directly if you prefer static linking:

```bash
gcc -o my_program my_program.c libadamw.a -lm
```

### Example Usage

##### One Optimizer Step Over a Block of Parameters

```c
#include <adamw.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    // A 2-value parameter block, a learning rate of 0.1 and a weight decay of
    // 0.01. The state holds the two moments, zero to start.
    struct adamw_state *state = adamw_state_create(2, 0.1, 0.01);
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

##### Compiling the Code

To compile your program, you might use a command like this, depending on your
setup:

```bash
gcc -o my_program my_program.c -ladamw
```

Replace `my_program.c` with the name of your source file. Make sure that
libadamw is correctly linked (see Installation). The program prints:

```text
after one step: 0.899000 -2.098000
```

### API

| Function | Description |
|---|---|
| `struct adamw_state *adamw_state_create(int parameter_count, double learning_rate, double weight_decay)` | Creates the optimizer state for a block of `parameter_count` values; the two moments start at zero and the step counter at zero; NULL on failure (a non-positive count, a non-positive learning rate or a negative weight decay). |
| `void adamw_state_destroy(struct adamw_state *state)` | Frees a state; NULL does nothing. |
| `int adamw_step(struct adamw_state *state, double *parameters, const double *gradient)` | One step over `parameters` in place with `gradient`, both of `parameter_count` values; returns 0 on success, 1 on a NULL argument, leaving the state untouched. |

The named constants: `ADAMW_BETA1` is `0.9`, `ADAMW_BETA2` is `0.999` and
`ADAMW_EPSILON` is `1e-8`, the values the common implementations use by default.

The state is public: `struct adamw_state` holds `int parameter_count`,
`double learning_rate`, `double weight_decay`, `long long step_count`, and the
two moments `double *first_moment` and `double *second_moment`, one value per
parameter. The state owns its two moments; `adamw_state_destroy` releases both.
The parameters are the caller's: the step updates them in place.

One step, per parameter value `theta` with the gradient `g`, at the step `t`
(counted from one):

```text
m_t   = beta1 * m_(t-1) + (1 - beta1) * g
v_t   = beta2 * v_(t-1) + (1 - beta2) * g * g
m_hat = m_t / (1 - beta1^t)
v_hat = v_t / (1 - beta2^t)
theta = theta * (1 - learning_rate * weight_decay)
theta = theta - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
```

The weight decay is decoupled: it shrinks the parameters directly, before the
Adam step, and is never added to the gradient.

### References

- Ilya Loshchilov and Frank Hutter, "Decoupled Weight Decay Regularization"
  (2019). <https://arxiv.org/abs/1711.05101> (AdamW).
- Diederik P. Kingma and Jimmy Ba, "Adam: A Method for Stochastic Optimization"
  (2014). <https://arxiv.org/abs/1412.6980> (Adam and the bias correction).

### License

This library is proprietary and all rights are reserved. See the LICENSE file
for details.

### Contact

Mr. Adrián Morelos - adrian.tech.enthusiast@gmail.com
