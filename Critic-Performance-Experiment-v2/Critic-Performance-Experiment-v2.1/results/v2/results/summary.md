# v2 results so far

## pendulum

- final length 100000; new critics: median 0.030, worst 0.035
- lost plasticity at the final length: plain seed0, plain seed1, plain seed2

| condition | seed | updates | score | early | lost plasticity |
|---|---|---|---|---|---|
| plain | 0 | 10000 | 0.119 | 0.354 | yes |
| plain | 0 | 50000 | 0.088 | 0.326 | yes |
| plain | 0 | 100000 | 0.076 | 0.326 | yes |
| plain | 1 | 10000 | 0.110 | 0.357 | yes |
| plain | 1 | 50000 | 0.064 | 0.337 | yes |
| plain | 1 | 100000 | 0.066 | 0.296 | yes |
| plain | 2 | 10000 | 0.111 | 0.346 | yes |
| plain | 2 | 50000 | 0.070 | 0.293 | yes |
| plain | 2 | 100000 | 0.074 | 0.310 | yes |

### Watch test (9 plain critics)

| diagnostic | correlation | inside each seed | passes |
|---|---|---|---|
| dead | -0.14 | seed 0 +0.87, seed 1 +nan, seed 2 +0.87 | no |
| dormant | -0.65 | seed 0 -0.87, seed 1 -1.00, seed 2 -0.50 | no |
| fau | +0.38 | seed 0 +1.00, seed 1 +0.50, seed 2 -0.50 | no |
| linearized | -0.43 | seed 0 +nan, seed 1 -0.87, seed 2 -0.87 | no |
| unevenness | -0.55 | seed 0 -1.00, seed 1 -0.50, seed 2 -0.50 | no |
| weight_norm | -0.55 | seed 0 -1.00, seed 1 -0.50, seed 2 -0.50 | no |
| srank | +0.80 | seed 0 +0.50, seed 1 +0.87, seed 2 +0.87 | no |

### Push tests

| push | added | removals that helped | verdict |
|---|---|---|---|
| A | 3/3 lost plasticity | 0/3 | pass |
| B | 3/3 lost plasticity | 0/3 | pass |
| C | 0/3 lost plasticity | 0/3 | fail |
| D | 3/3 lost plasticity (control 3/3) | 2/3 | fail |
| E | 3/3 lost plasticity (control 3/3) | - | fail |

## Conclusions

| diagnostic | pendulum | same in both |
|---|---|---|
| dead | can cause the loss, not shown to be what happened | - |
| dormant | can cause the loss, not shown to be what happened | - |
| fau | can cause the loss, not shown to be what happened | - |
| linearized | can cause the loss, not shown to be what happened | - |
| unevenness | no evidence it is involved | - |
| weight_norm | no evidence it is involved | - |
| srank | no evidence it is involved | - |
