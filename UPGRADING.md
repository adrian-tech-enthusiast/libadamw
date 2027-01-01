# Upgrading libadamw

What a program has to change for each new major version of libadamw, with the newest first.

## From version 3 to version 4

The compiler reports each call that has to change. For the same settings and gradients, each step
gives the same bits as before.

| Version 3 | Version 4 |
|---|---|
| one `struct adamw_state` for each block of a model | one `struct adamw` for the whole model, from the list of its parameters. Two blocks with other settings each have an optimizer of their own |
| `state = adamw_state_create(count, &settings);`, and the look at `NULL` | `status = adamw_create(blocks, block_count, &settings, &adamw);`. Each block has its parameters, its gradient, its count and a name |
| `struct adamw_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01};` | `struct adamw_settings settings = adamw_default_settings();`, and then `settings.learning_rate = 0.1;` |
| a weight decay of 0 in the settings of a bias | `takes_decay = false` in its block |
| `adamw_can_step()` for each block, and then `adamw_step(state, parameters, gradient)` for each one | `adamw_step(adamw, &error)`, which moves all blocks or none. `error` says which value was refused |
| `adamw_state_destroy(state);` | `adamw_destroy(&adamw);`, which sets `adamw` to `NULL` |
| `ADAMW_BETA1`, `ADAMW_BETA2`, `ADAMW_EPSILON` | the fields `beta1`, `beta2` and `epsilon` of the settings |

**Look at these yourself,** because the compiler says nothing:

| What | Version 3 | Version 4 |
|---|---|---|
| settings with `{.learning_rate = ..., .weight_decay = ...}` and no other field | were complete | are refused with `ADAMW_BAD_EPSILON`, because `epsilon` is 0. Begin with `adamw_default_settings()` |
| a weight decay that nobody sets | was 0 in `{.learning_rate = 0.1}` | is 0.01 in `adamw_default_settings()` |
| a learning rate of 0 | was refused | is taken: a step changes the moments, and no parameter |
| one array for the parameters and the gradient | was taken | is refused with `ADAMW_BAD_LIST` |
| a comparison of an answer with 1 | found each refusal | finds only `ADAMW_BAD_ARGUMENT`. Compare with `ADAMW_OK` |
| the arrays of the model | could be others at each step | have to stay where they are, as long as the optimizer is used |

Build your program again, also when it calls nothing that has changed: it asks for the file
`libadamw.so.4` then, and one that was built with version 4 never starts with another main version.

Version 4 needs version 4 of [liballocator](https://github.com/adrian-tech-enthusiast/liballocator)
and version 1 of [libparameter](https://github.com/adrian-tech-enthusiast/libparameter).

## From version 2 to version 3

| Version 2 | Version 3 |
|---|---|
| `adamw_state_create(count, learning_rate, weight_decay)` | `adamw_state_create(count, &settings)`; the compiler reports each old call |
| The fields of `struct adamw_state` were public | They aren't any more; the compiler reports each use |
| A learning rate above `1e100`, or a product of 1 or more of the learning rate and the weight decay, gave a state | `adamw_state_create()` gives `NULL` |
| A step with a gradient above `1e154` in size, or with a parameter that isn't finite, returned 0 | It returns 1 and changes nothing: look at the status |
| With a gradient that starts before the parameters in the same memory, a step took parameters that it had just changed for gradients | It takes the gradient that was there before the call |

A step that is in none of these rows gives the same bits as in version 2.
