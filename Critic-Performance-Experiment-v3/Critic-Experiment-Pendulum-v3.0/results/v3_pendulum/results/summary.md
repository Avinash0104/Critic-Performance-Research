# v3 results: pendulum

- new critics at rho 1: median 0.011, worst 0.015
- new critics at rho 0.01: median 0.155, worst 0.174
- A1's worst checkpoint: 2000

## Conclusions

- A1 at 10000: a new output layer closes 87% of the gap (range 85% to 89%): the loss sits in the output layer.
  - So rank collapse and hidden-layer scale cannot be its main cause, whatever Parts A-C say.
- A1 at 50000: a new output layer closes 70% of the gap (range 60% to 75%): the loss sits in the output layer.
  - So rank collapse and hidden-layer scale cannot be its main cause, whatever Parts A-C say.
- A1 at 2000: T4 AUC 9.81e-05, 0.000121, 0.000672; new critics' largest 0.000511. Mixed: T4 is worse in some seeds and not in others.

| property | necessary (A) | sufficient (B) | related (C) | conclusion |
|---|---|---|---|---|
| scale (any form) | yes | yes | no | the plan's table has no row for this combination |
| scale: hidden features | yes | no | no | the plan's table has no row for this combination |
| scale: output | yes | yes | no | the plan's table has no row for this combination |
| rank | - | - | no | no verdict: a needed part was not carried out |

## Part A: necessity

- **A2**: carried out; CONFOUNDED: SRank moved at 2000; SRank moved at 50000
  - at 2000: |Q| 0.381 (A1 38.2), h2 5.01 (A1 42.1, new 5.44), SRank 164 (A1 70, new 162)
  - at 50000: |Q| 3.96 (A1 392), h2 6.05 (A1 146, new 5.44), SRank 95 (A1 64, new 162)
  - TD loss/rho^2 at the end: 10.1 (A1 8.6)
- **A3**: NOT CARRIED OUT: SRank too low at 2000; SRank too low at 50000; CONFOUNDED: feat2 moved at 2000; feat2 moved at 50000
  - at 2000: |Q| 36.3 (A1 38.2), h2 17.9 (A1 42.1, new 5.44), SRank 121 (A1 70, new 162)
  - at 50000: |Q| 389 (A1 392), h2 45.7 (A1 146, new 5.44), SRank 125 (A1 64, new 162)
  - TD loss/rho^2 at the end: 8.21 (A1 8.6)
- **A4**: NOT CARRIED OUT: features too large at 2000; SRank too low at 2000
  - at 2000: |Q| 0.397 (A1 38.2), h2 11.7 (A1 42.1, new 5.44), SRank 124 (A1 70, new 162)
  - at 50000: |Q| 3.92 (A1 392), h2 6.56 (A1 146, new 5.44), SRank 136 (A1 64, new 162)
  - TD loss/rho^2 at the end: 9.68 (A1 8.6)

Share of A1's gap each arm closes (per seed):

| arm | at 2000 | at 50000 | prevents the loss |
|---|---|---|---|
| A2 | 109%, 121%, 100% | 164%, 145%, 171% | yes |
| A3 | 25%, 20%, 41% | 26%, 7%, -2% | no |
| A4 | 84%, 83%, 99% | 126%, 112%, 155% | no |

Effects, as a share of A1's gap (mean, range over seeds):

| checkpoint | scale | rank | interaction |
|---|---|---|---|
| 2000 | 85% (79% to 92%) | 4% (-9% to 20%) | 51% (42% to 59%) |
| 50000 | 140% (125% to 164%) | -9% (-13% to -6%) | 39% (14% to 63%) |

## Scores per arm (mean over seeds)

| updates | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| 500 | 0.118 | 0.153 | 0.047 | 0.191 |
| 1000 | 0.179 | 0.150 | 0.095 | 0.188 |
| 2000 | 0.220 | 0.134 | 0.160 | 0.180 |
| 5000 | 0.149 | 0.086 | 0.185 | 0.125 |
| 10000 | 0.154 | 0.120 | 0.173 | 0.116 |
| 25000 | 0.125 | 0.114 | 0.123 | 0.109 |
| 50000 | 0.112 | 0.094 | 0.101 | 0.124 |

## Where the loss sits (output-layer reset)

| arm | updates | share of the gap closed | range | where |
|---|---|---|---|---|
| A1 | 10000 | 87% | 85% to 89% | output layer |
| A1 | 50000 | 70% | 60% to 75% | output layer |
| A3 | 10000 | 100% | 98% to 102% | output layer |
| A3 | 50000 | 95% | 89% to 100% | output layer |

## Timing (A1, first checkpoint at which it happens)

| seed | lost plasticity | SRank fell | features grew |
|---|---|---|---|
| 0 | 500 | 500 | 500 |
| 1 | 500 | 500 | 500 |
| 2 | 500 | 500 | 500 |

## Part B: sufficiency

A1's gap at its worst checkpoint: 0.209

- **B1**: sufficient: no (0 of 3 critics)
  - seed 10: score 0.010, factors a 1.07, b_s 6.54
  - seed 11: score 0.008, factors a 1.14, b_s 6.85
  - seed 12: score 0.017, factors a 1.14, b_s 6.59
- **B2**: sufficient: yes (3 of 3 critics)
  - seed 10: score 0.140, factors k 672
  - seed 11: score 0.122, factors k 377
  - seed 12: score 0.117, factors k 406
- **B3**: NOT CARRIED OUT
  - seed 10: score 0.016, factors r 3; failed checks: target srank2: 62, wanted 69.67; other std_q: 0.04408 -> 0.1323
  - seed 11: score 0.009, factors r 2; failed checks: target srank2: 59, wanted 69.67; other feat2: 5.383 -> 4.037; other std_q: 0.07868 -> 0.0364
  - seed 12: score 0.016, factors r 1; failed checks: target srank2: 8, wanted 69.67; other feat2: 5.581 -> 2.971; other std_q: 0.07303 -> 0.1309
- **B4**: sufficient: no (0 of 3 critics)
  - seed 10: score 0.023, factors c 3.24
  - seed 11: score 0.024, factors c 3.47
  - seed 12: score 0.027, factors c 3.36

## Part C: relatedness

Correlation of score with each property along training (mean over seeds):

| arm | log_feat2 | log_absQ | srank2 | log_elr | ntk_erank |
|---|---|---|---|---|---|
| A1 | 0.079 | 0.079 | -0.132 | -0.079 | -0.063 |
| A2 | 0.119 | -0.690 | 0.146 | 0.246 | -0.643 |
| A3 | 0.571 | 0.571 | -0.168 | -0.571 | 0.556 |
| A4 | 0.611 | -0.730 | -0.600 | 0.190 | -0.849 |

Mixed model (143 critics, 0 left out):

| predictor | coefficient | 95% low | 95% high |
|---|---|---|---|
| log_feat2 | -0.032 | -0.050 | -0.014 |
| log_absQ | -0.019 | -0.047 | 0.009 |
| srank2 | -0.014 | -0.026 | -0.003 |
| log_elr | -0.052 | -0.067 | -0.038 |
| log_step | -0.062 | -0.094 | -0.029 |

Related: log_feat2 no, log_absQ no, srank2 no

Edited critics, predicted by the model fitted without them:

| critic | predicted | actual |
|---|---|---|
| edit_B1_seed10 | -0.005 | 0.010 |
| edit_B1_seed11 | 0.000 | 0.008 |
| edit_B1_seed12 | 0.004 | 0.017 |
| edit_B2_seed10 | 0.531 | 0.140 |
| edit_B2_seed11 | 0.471 | 0.122 |
| edit_B2_seed12 | 0.487 | 0.117 |
| edit_B3_seed10 | 0.068 | 0.016 |
| edit_B3_seed11 | 0.109 | 0.009 |
| edit_B3_seed12 | 0.167 | 0.016 |
| edit_B4_seed10 | 0.136 | 0.023 |
| edit_B4_seed11 | 0.136 | 0.024 |
| edit_B4_seed12 | 0.143 | 0.027 |

AIC (lower fits better): NTK -405.8, scale and rank -406.9
