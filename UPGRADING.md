# Upgrading libadamw

What a program has to change for each new major version of libadamw, with the newest first.

## From version 2 to version 3

| Version 2 | Version 3 |
|---|---|
| `adamw_state_create(count, learning_rate, weight_decay)` | `adamw_state_create(count, &settings)`; the compiler reports each old call |
| The fields of `struct adamw_state` were public | They aren't any more; the compiler reports each use |
| A learning rate above `1e100`, or a product of 1 or more of the learning rate and the weight decay, gave a state | `adamw_state_create()` gives `NULL` |
| A step with a gradient above `1e154` in size, or with a parameter that isn't finite, returned 0 | It returns 1 and changes nothing: look at the status |
| With a gradient that starts before the parameters in the same memory, a step took parameters that it had just changed for gradients | It takes the gradient that was there before the call |

A step that is in none of these rows gives the same bits as in version 2.
