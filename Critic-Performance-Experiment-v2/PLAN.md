# Critic Performance Experiment v2: Plan

Written 2026-12-07; merged into one standardized plan for both environments 2026-12-12.

**Status — Pendulum:** stage 0's checks all passed (reports in
`Critic-Experiment-Pendulum-v2.0/results/stage0/`); `check.py` was then removed, as its job was done.
On 2026-12-09 the design was narrowed: plain critics only, 3 seeds, 10 new critics. No later
stage has been run.
**Status — LunarLander:** written 2026-12-12. Not yet run.

This plan covers both environments. Section 4 lists what's shared and what differs.

## 1. Question

Are any of the cheap diagnostics **related to**, or **responsible for**, a critic losing its ability to learn (its plasticity)?

## 2. Background

- In a check with the kind of test used here (one random offset, best of five learning rates), v1's Pendulum critics after 1M updates scored 0.11–0.14 and new critics 0.03–0.05. Lower is better. So something is lost.
- v1 cannot say why, because it never changed one property at a time.
- v2 trains plain critics (3 seeds), **watches** which diagnostics follow the loss, then **pushes** one property at a time by hand.

v2 is small: a critic only. No actor, no online phase, no returns.

## 3. Terms

| Term | Meaning |
|---|---|
| New critic | freshly initialised, never trained |
| Run | one training of one critic: one environment, one seed |
| Update | one training step |
| Random offset | a fixed number between -1 and 1 for each transition, added to the critic's own output for the critic to learn (section 6) |
| Offset network | the fixed, never-trained random network that produces the random offsets |
| Score | how much of the random offset the critic failed to learn (section 6); lower is better |
| Lost plasticity | the critic learns clearly worse than new critics: its score is worse than all 10 of them **and** at least 1.5 times their median |
| Worst learners | the 3 worst-scoring critics among those that lost plasticity, at the final length (fewer if fewer lost it) |

## 4. Setup

### Environments and data

Both environments reuse a v1 offline buffer, read-only; v2 does not rebuild it.

| | Pendulum-v1 | LunarLanderContinuous-v3 |
|---|---|---|
| Source buffer | v1's buffer (20,000 transitions), `../../Critic-Performance-Experiment-v1/Critic-Experiment-Pendulum-v1.0/results/results/pendulum_offline_buffer.npz` | v1's buffer (20,000 transitions, identical across all six of v1's LunarLander runs - built from a dataset seed fixed independently of training seed), copied locally into `Critic-Experiment-LunarLander-v2.0/data/lunarlander_offline_buffer.npz` |
| Usable transitions | 19,900 (confirmed, stage 0) | not yet computed - run not yet done |
| How seeds run | one after another | one per notebook, in parallel, then one combine run |
| Probes (learning test, section 6) | run afterwards by hand | run at the end of the combine run |

A transition is **usable** if the episode truly ended there, or the next row belongs to the same episode (`next_obs[i] == obs[i+1]`), so the next action is known.

### Critic and training

| Setting | Value |
|---|---|
| Network | v1's `QNetwork`: state + action → 256 → 256 → 1, ReLU |
| Target | `r + 0.99 * (1 - done) * Q_target(s', a')`, where `a'` is the next action in the data |
| Loss | mean squared error |
| Optimiser | Adam, learning rate 3e-4 |
| Batch | 256 usable transitions |
| Target network | soft update, tau = 0.005 |
| Length | 100,000 updates |
| Checkpoints | at 10,000, 50,000 and 100,000: network, target network, optimiser, random state |

The seed fixes the starting weights (the same as new critic number *seed*) and the batch order.

## 5. Training runs

Every run is plain training as set out in section 4; only the seed differs. There are 3 runs per environment: seeds 0, 1 and 2.

- **Pendulum**: trained one after the other, in one process: `python run.py`.
- **LunarLander**: trained one seed per notebook, in parallel, then combined:

```
python run.py --seed 0     # seeds 1 and 2 in other notebooks, at the same time
python run.py --combine --from <the three outputs>
```

A LunarLander seed run trains to 100,000 updates and tests its three checkpoints. The combine run tests the 10 new critics, runs the watch test, builds and tests the pushed critics, and runs the two probes. If no critic has lost plasticity, the combine run says to train each seed on to 250,000. Run the combine on the same kind of machine as the seeds: scores differ a little between machines.

**Divergence.** If the average |Q| on the data goes above (largest reward size in use) / 0.01, stop the run, report it, and leave it out of the conclusions.

## 6. The learning test

### The random offset

For each transition (state `s`, action `a`):

```
offset(s, a) = sin(100000 * offset_network(s, a))
```

- The **offset network** has the same shape as the critic: state and action in, two layers of 256 with ReLU, one number out. Its weights are random and it is never trained; its only job is to produce the offsets. Random offset A comes from an offset network built with seed 901, random offset B from one built with seed 902.
- `sin` keeps the result between -1 and 1.
- Because of the factor 100,000, the offset goes up and down once when the input changes by about 0.001. Test points are typically 0.2–0.3 apart, so one point's offset says nothing about its neighbour's (measured correlation about 0). To the critic they look like random numbers.
- It is not noise that changes between steps: the same (s, a) always has the same value, and every critic gets the same values.

Example from Pendulum: on one transition v1's Cal-QL critic (seed 0, 1M updates) outputs -285.911 and random offset A is +0.825, so the target is -285.086.

### The test, for one saved critic

1. Take usable transitions (random seed 0), the same for every critic in that environment: **256 for Pendulum; 1,024 for LunarLander, in batches of 256** (with only 256 points, new LunarLander critics score 0.000 - no signal).
2. Target = the critic's own output on them **plus** the random offset. The critic keeps what it already says; the offset is the new thing to learn.
3. Train a copy: fresh Adam, 10,000 steps of 256 transitions each. That is all of them every step (Pendulum); for LunarLander, cycle through the 1,024 points in batches of 256.
4. Score = mean squared error to the target over all the points, divided by the variance of the offsets. About 1 means nothing was learned and 0 means it was learned exactly. Take the median over steps 9,000–10,000 (recorded every 25 steps). The median over steps 400–500 is saved as the early score.
5. Do this at learning rates **1e-3, 3e-4 and 3e-5** with random offset A. Then run random offset B at the best of the three.
6. **The critic's score is the average of A and B at that rate.**

Test 10 new critics (seeds 0–9) the same way, per environment.

## 7. Diagnostics

Measured before the test, on 1,024 usable transitions (random seed 0), for both environments. For the first four, use the average of the two hidden layers, and also save each layer. Definitions follow v1's `diagnostics.py`; unevenness is new.

| Diagnostic | Definition | Expected with lost plasticity | Push |
|---|---|---|---|
| Dead units | share of units that output 0 for every input | more | A |
| Dormant units | share of units whose average output is at most 0.1 of the layer's average | more | A |
| FAU | share of (unit, input) pairs that are active | less | A |
| Linearized units | share of units active for every input | more | B |
| Layer unevenness | largest / smallest layer growth. Growth = a layer's weight size / the new critics' average | more | C |
| Weight norm | size of all weights and biases | more | D |
| SRank | number of singular values of the last hidden layer's output needed to reach 99% of their sum | less | E (adding only) |

- A new Pendulum critic is not at zero: in its second layer about 21% of units are dormant, 5% dead and 4% linearized. (LunarLander's new-critic baseline: not yet measured.)
- Weight norm and SRank cannot be changed alone. Weight norm is tied to the size of the outputs, and SRank can only be lowered cleanly. Pushes D and E (section 9) are the best versions found on Pendulum; read their limits there.

## 8. Watch test

Using the plain critics at 10,000, 50,000 and the final length: 3 seeds × 3 checkpoints = 9 critics per environment.

1. For each diagnostic, take the rank (Spearman) correlation between its value and the score over the 9 critics.
2. A diagnostic **passes** if the correlation is at least 0.5 in the expected direction, and has that same sign inside each seed (3 checkpoints each).

Checkpoints from one run are not independent, and many diagnostics change just because training goes on, so 9 critics from 3 runs make a weak basis. Read a pass as a warning sign that the push tests then check.

**Plots.** `analyze.py` also draws one picture per environment (`results/plots/watch_pendulum.png`, `results/plots/watch_lunarlander.png`): the score and each diagnostic at the 3 checkpoints, one line per seed, with the range of the 10 new critics as a grey band (and the loss line on the score panel). The pass or fail above is decided by the correlation rule, not by looking at the picture; the picture is for reading the pattern directly.

## 9. Push tests

**One change at a time. No combined pushes.** Every pushed critic gets the learning test.

Pushes were designed and calibrated on **Pendulum only** (section "Is each push strong enough?" below); they have not yet been calibrated for LunarLander (see section 13).

- **Add:** put the property into new critics 0, 1 and 2, and see whether they then learn worse.
- **Remove:** take it out of the worst learners, and see whether they then learn better.
- **Strength:** what the worst learners have on average, layer by layer, but never less than a minimum chosen so that the push can be detected (see "Is each push strong enough?"). There is one level only.

| Push | Add | Remove | Control for the removal |
|---|---|---|---|
| A: switched-off units | switch units off (incoming weights 0, bias -0.1) | recycle the dormant units | recycle as many random units |
| B: linearized units | raise units' biases so they stay active for every input | recycle the linearized units | recycle as many random units |
| C: unevenness | give the layers the worst learners' proportions | restore a new critic's proportions | none |
| D: weight norm | multiply all weights by k (biases by k, k², k³), so the weight norm reaches the target (see below) | the same with k below 1, down to a new critic's weight norm | the same outputs made by changing only the last layer |
| E: SRank | in the last hidden layer, give each unit a random size: multiply its incoming weights and bias by it, divide its outgoing weights by it | none | the same random sizes in the first hidden layer |

Push D has a control for adding and one for removing; push E has one for adding. A control for a removal is made on the same worst learner.

### Details

- **Recycle:** give the unit new random incoming weights and bias, scaled to the median incoming size of the units that are kept, and set its outgoing weights to 0. This is ReDo plus the size scaling. On v1's 1M Pendulum critics, plain ReDo left most dormant second-layer units still dormant (in one critic 59% → 55%); with scaling the share fell to 28%.
- **A, strength for adding:** switch off random units until the layer's dead share equals the worst learners' (at least 70%, at most 90%). Linearized units are left alone, so that only one property changes.
- **B, strength for adding:** the same for the linearized share (at least 50%). Add to the bias until the value before the ReLU is at least 0.1 on all usable transitions. Do layer 1, then layer 2. Dead units are left alone.
- **C:** for layer growths g1, g2, g3, let `c_i = g_i / (g1*g2*g3)^(1/3)`. Adding multiplies a new critic's three layers by the worst learners' `c_i`. Removing divides a worst learner's layers by its own `c_i`. If the three weight multipliers are k1, k2, k3, multiply the three biases by k1, k1·k2 and k1·k2·k3. Outputs then stay exactly the same. Strength for adding: the worst learners' proportions, but never milder than v1's Pendulum pattern (0.16, 1.9, 3.3).
- **Control for A and B:** its units are picked at random from all units, so when many units are dormant it includes many of them. This is more likely to hide a real effect than to create a false one.
- **D, how it works:** every layer is multiplied by k, so the network computes the same function with its outputs multiplied by k³, and the weight norm grows with k. The k is found so that the weight norm reaches the target. Target: the worst learners' average weight norm, but at least four times a new critic's. Removing sets the weight norm to a new critic's average, which also shrinks the outputs (for large critics, to nearly 0).
- **D, why it is confounded:** weight norm and output size move together, so adding D also makes the critic's outputs larger. The control computes exactly the same function, but with the change made in the last layer only (its weight norm is then even larger, all in one layer). If the control loses plasticity as well, the output size is what matters. If only the full scaling does, the size of the earlier layers' weights matters. Reading: Lyle et al. 2024 found that growth of the weights changes the effective learning rate.
- **E, how it works:** unit u of the last hidden layer gets incoming weights and bias times `exp(sigma·z_u)` and outgoing weights divided by it, where `z` is random normal. The outputs stay exactly the same, and the spread of unit sizes lowers the SRank. Target: the worst learners' average SRank, but at least 90% below a new critic's (the largest drop allowed). The sigma that reaches the target is found by search, up to 3.5.
- **E, why only adding:** there is no clean way to raise SRank. On v1's 1M Pendulum critics, making unit sizes equal moved SRank from 73 to 76, and recycling nearly the whole layer reached only about 115 of the 162 a new critic has, while destroying the outputs. So SRank has no removal.
- **E, side effect:** unit sizes change which units count as dormant (the share in the second layer rose from about 20% to about 45% at the pushed level). The control, which changes the first layer in the same way, shows the same rise there. SRank falls here by uneven unit sizes, which may not be how it falls during training (redundant units). It also makes the weight norm very large (thousands); the control does the same, which is part of why it is there.

Count: 15 critics with a property added (5 pushes × 3 critics) + 6 controls for adding D and E (2 pushes × 3 critics) + 21 with a removal or its control (3 worst learners × A, A control, B, B control, C, D, D control) = 42, per environment.

**Check every push.** Measure the diagnostics again. The intended change is the planned level when adding, and a new critic's usual level when removing (for D, its weight norm). If the targeted diagnostic moved less than half as far as intended, report the push as not carried out.

**A push passes if either:**

- adding makes all 3 new critics lose plasticity (for D and E, and the control does not make all 3 lose plasticity as well); or
- removing closes at least half of each treated critic's gap to the new critics' median, and closes more than its control (C has no control; E has no removal).

### Is each push strong enough? (Pendulum calibration)

Before the doses were fixed (2026-12-09, script not kept in the project), new Pendulum critics 0–2 were pushed at several doses and given the learning test. Having lost plasticity here means a score above 0.050, the worst of the 10 new critics (they scored 0.023–0.050, median 0.028; 1.5 times the median is 0.042).

| Push | Dose tried | Scores | Lost plasticity | Used |
|---|---|---|---|---|
| A | 50% units off | 0.054, 0.062, 0.063 | 3/3, barely | |
| A | 70% units off | 0.076, 0.101, 0.140 | 3/3 | yes |
| B | 50% linearized | 0.113, 0.124, 0.143 | 3/3 | yes |
| C | v1's Pendulum pattern | 0.022, 0.029, 0.030 | 0/3 | yes |
| D | weight norm × 2 | 0.033, 0.034, 0.056 | 1/3 | |
| D | weight norm × 3 | 0.054, 0.060, 0.072 | 3/3, barely | |
| D | weight norm × 4 | 0.066, 0.079, 0.089 | 3/3 | yes |
| E | SRank down 50% | 0.021, 0.029, 0.031 | 0/3 | |
| E | SRank down 75% | 0.029, 0.040, 0.063 | 1/3 | |
| E | SRank down 90% | 0.052, 0.074, 0.117 | 3/3, one barely | yes |

- Each dose is the minimum used. When the worst learners have more, their level is used.
- C had no effect even at v1's most extreme Pendulum pattern, so a C result of "fail" means only that this much unevenness does not hurt.
- E is only just detectable at the largest drop allowed, so an E "fail" is weak evidence.
- These are single tests on 3 new Pendulum critics. A push that fails here may work at a stronger dose; a later experiment can use stronger pushes.
- LunarLander has not had its own calibration pass; see section 13.

## 10. Conclusions

For each diagnostic:

| Watch | Push | Conclusion |
|---|---|---|
| pass | pass | likely a cause |
| pass | fail | a warning sign, or not enough on its own |
| fail | pass | can cause the loss, but not shown to be what happened here |
| fail | fail | no evidence it is involved |

- With no push result (a push not carried out), a watch pass means "warning sign only" and a fail means "no evidence".
- SRank's push can only add. Its result is weaker than that of the pushes that can also remove, and it shows only that this way of lowering SRank can hurt.
- Dead units, dormant units and FAU share push A, so its result applies to them as a group.
- This table is written for a loss that grows steadily with training. If an environment's run loses most plasticity very early (before the first checkpoint - see LunarLander's known risk in section 13), read the scores and push results directly instead of relying on this table.

## 11. Stages

| Stage | Environment | Work | Runs | Time |
|---|---|---|---|---|
| 0 | Pendulum | write code, make data, run checks | – | done |
| 1 | Pendulum | plain seeds 0, 1 and 2, tested at all 3 checkpoints; 10 new critics | 3 | about 1.3 h |
| 2 | Pendulum | pushes (42 critics) | – | 1–2 h |
| 1 | LunarLander | 3 seeds in parallel notebooks (100k updates each) + 1 combine run (tests new critics, watch test, pushes, probes) | 4 (3 seed notebooks + 1 combine) | not yet run |
| 2 | LunarLander | pushes (42 critics), via the combine run | – | not yet run |

Pendulum estimates are for one process at a time on this machine. Stage 0 measured about 4–6 ms per update and 2–3 minutes to test one critic. LunarLander estimates are not yet available (not yet run).

### Stage 0 checks (all passed on 2026-12-07, Pendulum)

| Check | Result |
|---|---|
| Pendulum data gives 19,900 usable transitions | 19,900 |
| The test gives values close to the earlier check: 0.11–0.14 for v1's 1M Pendulum critics, 0.03–0.05 for new ones (random offset A at the best rate). Accepted ranges, set before the run: 0.08–0.17 and 0.02–0.07 | 0.086–0.111 and 0.029–0.032. The 1M critics came out lower than in the earlier check; why was not looked into |
| Push C leaves outputs unchanged; pushes A and B and recycling change their diagnostic as intended | yes, with v1's 1M Pendulum critics standing in for critics that lost plasticity |
| The same seed run twice gives the same network | yes, also after stopping and resuming |

A later check (2026-12-09, script not kept in the project) ran the real training code with shortened settings and confirmed that a run that blows up stops and is marked as diverged, and that a normal run is not stopped.

A check of pushes D and E (2026-12-09, script not kept in the project), using v1's three 1M Pendulum IQL critics in place of worst learners: 42 pushed critics are made; D and its control compute the same function (largest relative difference 1.8e-06); E and its control leave the outputs unchanged (3.6e-07) and the control leaves SRank alone; every push moved its diagnostic at least half as far as intended; and the analysis rules give the right pass/fail on made-up results.

LunarLander has not yet had an equivalent stage 0 check.

### Decision rules (fixed in advance, both environments)

- After stage 1, if none of the 3 plain critics has lost plasticity at 100,000: continue all three to 250,000 and test again. If one then has, use 250,000 as the final length from there on, with checkpoints at 10,000, 50,000 and 250,000 (training takes about 2.5 times longer). If still not, stop and report that.
- A run that diverged is left out of the conclusions.
- No seeds are added.
- If no critic has lost plasticity at the final length, there are no worst learners and stage 2 is not run: nothing exists to match the pushes to.

## 12. Files

```
Critic-Experiment-Pendulum-v2.0/
  PLAN.md             this file (shared with LunarLander)
  config.yaml         every number in this plan, Pendulum values
  networks.py         from v1
  diagnostics.py      from v1, plus layer unevenness
  data.py             loads the Pendulum dataset (reads v1's buffer directly)
  probes.py           the two random-offset probes
  train.py            one run: --env --seed
  test.py             learning test and diagnostics for saved or new critics
  push.py             make pushed critics
  analyze.py          tables, plots, watch test, conclusions
  run.py              runs everything in order (section 5)
  requirements.txt    torch, numpy, scipy, matplotlib, pyyaml
  checkpoints/  results/

Critic-Experiment-LunarLander-v2.0/
  PLAN.md             this file (shared with Pendulum)
  config.yaml         every number in this plan, LunarLander values
  networks.py         from v1
  diagnostics.py      from v1, plus layer unevenness
  data.py             loads the LunarLander dataset (local copy)
  data/               lunarlander_offline_buffer.npz (copied from v1, not rebuilt)
  probes.py           the two random-offset probes
  train.py            one run: --seed
  test.py             learning test and diagnostics for saved or new critics
  push.py             make pushed critics
  analyze.py          tables, plots, watch test, conclusions
  run.py              runs everything in order, or one seed / the combine (section 5)
  requirements.txt    torch, numpy, scipy, matplotlib, pyyaml
  results/
```

- `test.py` writes one file per critic to `results/tests/`. `analyze.py` collects them into `results/tests.csv` (one row per tested critic: environment, condition, seed, updates, push, lost plasticity, score, early score, best rate and all diagnostics) and writes `results/summary.md` and the plot(s) in `results/plots/`.
- **Pendulum**: `run.py` does the whole experiment with one command, `python run.py`: it trains the seeds one after the other, tests the new critics and every saved critic, writes the tables and plots, applies the decision rules in section 11 (train on to 250,000 updates if no critic has lost plasticity; stop if still none), then builds and tests the pushed critics. Started again after a stop, it skips finished work.
- **LunarLander**: `run.py --seed N` trains and tests one seed's checkpoints only, for a single parallel notebook. `run.py --combine --from <the three seeds' outputs>` does everything that depends on all three seeds: tests the new critics, watch test, pushes, and the two probes.
- To run either elsewhere (for example Kaggle): zip the environment's folder (it needs to hold the code and - for LunarLander - the `data/` buffer file, in the layout the code expects), upload it as a private dataset, unzip it on Kaggle, `cd` into the folder, `pip install -r requirements.txt`, then run as in section 5. Results appear in `results/`.
- `test.py` skips critics it has already tested. After changing the test, run it with `--force`.

## 13. Not covered, and limits

- v1's second question (does lost plasticity limit online improvement?) is not tested: there is no online phase.
- The critic is trained plainly, not with Cal-QL or IQL, so results may not carry over to them.
- One kind of learning test, 3 seeds and 10 new critics, per environment. The baseline for lost plasticity is rough: new Pendulum critics range from 0.023 to 0.050 by luck alone.
- Only plain training. Other ways of training are not tested (see Ideas for later).
- How small a loss the learning test can catch is not known.
- New critics do best at 1e-3, the highest learning rate tried. A higher one might suit them even better.
- A push is a hand edit. It shows what can hurt or help, not how that arose during training.
- Each push is made at one dose only.
- The weight norm and SRank pushes are not clean (section 9): D also changes the output size, and E lowers SRank by uneven unit sizes, not by redundant units, and cannot raise it.
- No fixes such as layer normalisation, and no combined pushes.
- The push doses (section 9) were calibrated on Pendulum only, not on LunarLander - they may need their own calibration pass before being trusted there.
- Pendulum's run lost most plasticity before 10,000 updates, where no checkpoint is saved. LunarLander keeps the same checkpoint schedule (10,000 / 50,000 / final) so the two runs can be compared, but if it loses plasticity just as early the same gap will apply there too.
- One dataset, one behaviour policy, per environment.

### Ideas for later (not in the code)

Ways to train a critic that might make it lose plasticity, to try if plain training does not:

- **Moving targets:** replace the reward with a new made-up reward every 5,000 updates, so the critic keeps chasing new answers (Lyle et al. 2023; Sokar et al. 2023).
- **Priming:** train on only 100 transitions for the first 50,000 updates, then on all of them (Nikishin et al. 2022).

## 14. Where the design comes from

Links are in `Project Context/Critic Plasticity Research/Context.md`, under Resources.

| Part | Source |
|---|---|
| Learning test | Lyle et al. 2024, building on Lyle et al. 2023 |
| Recycling units | Sokar et al. 2023 (ReDo); the size scaling is added here |
| Linearized units, uneven layers | Lyle et al. 2024 |
| SRank (definition) | Kumar et al. 2021 |
| Weight norm pushes | Lyle et al. 2024 (rescaling the weights; effective learning rate); the edits D and E are chosen here |
| Chosen here | critic-only training, the three learning rates (from the v1 Pendulum check), the rule for lost plasticity, the watch and push rules, push strengths, pushes D and E |
