# v3 results: lunarlander

- new critics at rho 1: median 0.006, worst 0.008
- new critics at rho 0.01: median 0.034, worst 0.050
- A1's worst checkpoint: 50000

## Conclusions

- A1 at 10000: a new output layer closes 91% of the gap (range 80% to 100%): the loss sits in the output layer.
  - So rank collapse and hidden-layer scale cannot be its main cause, whatever Parts A-C say.
- A1 at 50000: a new output layer closes 95% of the gap (range 91% to 98%): the loss sits in the output layer.
  - So rank collapse and hidden-layer scale cannot be its main cause, whatever Parts A-C say.
- A1 at 50000: T4 AUC 0.000842, 0.000839, 0.00101; new critics' largest 0.00078. Worse on T4 too: the loss is a general loss of the ability to learn.

| property | necessary (A) | sufficient (B) | related (C) | conclusion |
|---|---|---|---|---|
| scale (any form) | yes | yes | no | the plan's table has no row for this combination |
| scale: hidden features | yes | no | no | the plan's table has no row for this combination |
| scale: output | yes | yes | no | the plan's table has no row for this combination |
| rank | no | - | no | no verdict: a needed part was not carried out |

## Part A: necessity

- **A2**: carried out
  - at 50000: |Q| 0.0995 (A1 9.94), h2 0.594 (A1 8.35, new 1.42), SRank 137 (A1 165, new 170)
  - TD loss/rho^2 at the end: 0.176 (A1 0.171)
- **A3**: carried out
  - at 50000: |Q| 9.93 (A1 9.94), h2 8.41 (A1 8.35, new 1.42), SRank 165 (A1 165, new 170)
  - TD loss/rho^2 at the end: 0.174 (A1 0.171)
- **A4**: carried out
  - at 50000: |Q| 0.0988 (A1 9.94), h2 0.604 (A1 8.35, new 1.42), SRank 166 (A1 165, new 170)
  - TD loss/rho^2 at the end: 0.175 (A1 0.171)

Share of A1's gap each arm closes (per seed):

| arm | at 50000 | prevents the loss |
|---|---|---|
| A2 | 116%, 116%, 103% | yes |
| A3 | -1%, -14%, -0% | no |
| A4 | 115%, 116%, 128% | yes |

Effects, as a share of A1's gap (mean, range over seeds):

| checkpoint | scale | rank | interaction |
|---|---|---|---|
| 50000 | 118% (116% to 123%) | 2% (-7% to 13%) | -14% (-25% to -1%) |

## Scores per arm (mean over seeds)

| updates | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| 500 | 0.007 | 0.033 | 0.008 | 0.034 |
| 1000 | 0.009 | 0.032 | 0.008 | 0.027 |
| 2000 | 0.013 | 0.039 | 0.014 | 0.041 |
| 5000 | 0.030 | 0.045 | 0.031 | 0.039 |
| 10000 | 0.047 | 0.041 | 0.052 | 0.042 |
| 25000 | 0.066 | 0.036 | 0.073 | 0.032 |
| 50000 | 0.069 | 0.027 | 0.072 | 0.022 |

## Where the loss sits (output-layer reset)

| arm | updates | share of the gap closed | range | where |
|---|---|---|---|---|
| A1 | 10000 | 91% | 80% to 100% | output layer |
| A1 | 50000 | 95% | 91% to 98% | output layer |
| A2 | 10000 | 391% | 190% to 591% | output layer |
| A3 | 10000 | 97% | 91% to 101% | output layer |
| A3 | 50000 | 92% | 89% to 93% | output layer |
| A4 | 10000 | 565% | 239% to 950% | output layer |

## Timing (A1, first checkpoint at which it happens)

| seed | lost plasticity | SRank fell | features grew |
|---|---|---|---|
| 0 | 1000 | - | 2000 |
| 1 | 1000 | - | 5000 |
| 2 | 1000 | - | 2000 |

## Part B: sufficiency

A1's gap at its worst checkpoint: 0.063

- **B1**: sufficient: no (0 of 3 critics)
  - seed 10: score 0.008, factors a 0.868, b_s 6.35
  - seed 11: score 0.005, factors a 0.864, b_s 6.81
  - seed 12: score 0.006, factors a 0.997, b_s 6.83
- **B2**: sufficient: yes (3 of 3 critics)
  - seed 10: score 0.234, factors k 891
  - seed 11: score 0.214, factors k 456
  - seed 12: score 0.173, factors k 928
- **B3**: NOT CARRIED OUT
  - seed 10: score 0.007, factors r 83
  - seed 11: score 0.003, factors r 256
  - seed 12: score 0.004, factors r 36; failed checks: other std_q: 0.009928 -> 0.01547
- **B4**: sufficient: no (0 of 3 critics)
  - seed 10: score 0.015, factors c 13.6
  - seed 11: score 0.008, factors c 13.6
  - seed 12: score 0.007, factors c 14.1

## Part C: relatedness

Correlation of score with each property along training (mean over seeds):

| arm | log_feat2 | log_absQ | srank2 | log_elr | ntk_erank |
|---|---|---|---|---|---|
| A1 | 0.976 | 0.976 | -0.358 | -0.976 | 0.817 |
| A2 | -0.103 | -0.111 | 0.347 | 0.183 | 0.048 |
| A3 | 0.976 | 0.976 | -0.420 | -0.976 | 0.810 |
| A4 | 0.095 | -0.341 | 0.348 | 0.119 | -0.167 |

Mixed model (143 critics, 0 left out):

| predictor | coefficient | 95% low | 95% high |
|---|---|---|---|
| log_feat2 | 0.000 | -0.004 | 0.004 |
| log_absQ | 0.011 | nan | nan |
| srank2 | -0.001 | nan | nan |
| log_elr | -0.027 | nan | nan |
| log_step | -0.012 | -0.020 | -0.005 |

Related: log_feat2 no, log_absQ no, srank2 no

Edited critics, predicted by the model fitted without them:

| critic | predicted | actual |
|---|---|---|
| edit_B1_seed10 | 0.051 | 0.008 |
| edit_B1_seed11 | 0.053 | 0.005 |
| edit_B1_seed12 | 0.054 | 0.006 |
| edit_B2_seed10 | 0.125 | 0.234 |
| edit_B2_seed11 | 0.111 | 0.214 |
| edit_B2_seed12 | 0.123 | 0.173 |
| edit_B3_seed10 | 0.005 | 0.007 |
| edit_B3_seed11 | 0.003 | 0.003 |
| edit_B3_seed12 | 0.003 | 0.004 |
| edit_B4_seed10 | -0.012 | 0.015 |
| edit_B4_seed11 | -0.013 | 0.008 |
| edit_B4_seed12 | -0.015 | 0.007 |

AIC (lower fits better): NTK -648.1, scale and rank -607.6
