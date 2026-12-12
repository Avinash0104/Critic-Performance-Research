# v2 results so far

## lunarlander

- final length 100000; new critics: median 0.023, worst 0.028
- lost plasticity at the final length: plain seed0, plain seed1, plain seed2

| condition | seed | updates | score | early | lost plasticity |
|---|---|---|---|---|---|
| plain | 0 | 10000 | 0.077 | 0.626 | yes |
| plain | 0 | 50000 | 0.074 | 0.564 | yes |
| plain | 0 | 100000 | 0.071 | 0.539 | yes |
| plain | 1 | 10000 | 0.093 | 0.622 | yes |
| plain | 1 | 50000 | 0.073 | 0.565 | yes |
| plain | 1 | 100000 | 0.068 | 0.523 | yes |
| plain | 2 | 10000 | 0.077 | 0.620 | yes |
| plain | 2 | 50000 | 0.062 | 0.571 | yes |
| plain | 2 | 100000 | 0.054 | 0.532 | yes |

### Watch test (9 plain critics)

| diagnostic | correlation | inside each seed | passes |
|---|---|---|---|
| dead | +0.62 | seed 0 +0.87, seed 1 +0.87, seed 2 +0.87 | yes |
| dormant | +0.41 | seed 0 +1.00, seed 1 -0.50, seed 2 +0.50 | no |
| fau | +0.27 | seed 0 +1.00, seed 1 +1.00, seed 2 +1.00 | no |
| linearized | +0.21 | seed 0 +1.00, seed 1 -1.00, seed 2 +0.00 | no |
| unevenness | -0.93 | seed 0 -1.00, seed 1 -1.00, seed 2 -1.00 | no |
| weight_norm | -0.80 | seed 0 -1.00, seed 1 -1.00, seed 2 -1.00 | no |
| srank | -0.57 | seed 0 -0.50, seed 1 -0.50, seed 2 -1.00 | yes |

### Push tests

| push | added | removals that helped | verdict |
|---|---|---|---|
| A | 3/3 lost plasticity | 0/3 | pass |
| B | 3/3 lost plasticity | 0/3 | pass |
| C | 0/3 lost plasticity | 0/3 | fail |
| D | 3/3 lost plasticity (control 3/3) | 0/3 | fail |
| E | 3/3 lost plasticity (control 3/3) | - | fail |

## Conclusions

| diagnostic | lunarlander | same in both |
|---|---|---|
| dead | likely a cause | - |
| dormant | can cause the loss, not shown to be what happened | - |
| fau | can cause the loss, not shown to be what happened | - |
| linearized | can cause the loss, not shown to be what happened | - |
| unevenness | no evidence it is involved | - |
| weight_norm | no evidence it is involved | - |
| srank | warning sign, or not enough on its own | - |
