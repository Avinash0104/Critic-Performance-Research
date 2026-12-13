# Critic Plasticity Experiment v3.0: Plan

Written 2026-12-12. Folder: `Critic-Performance-Experiment-v3/Critic-Experiment-Pendulum-v3.0/`.

**Status:** not built. This file is the full specification. Build it, run stage 0 (section 13), then the full run.

**Instructions for the builder (Claude Code):**
- Reuse the v2 code where it fits (`../../Critic-Performance-Experiment-v2/Critic-Experiment-Pendulum-v2.0/`, called v2.1 elsewhere in this plan): `networks.py` (QNetwork), `data.py` (usable transitions), `diagnostics.py`, and the structure of `train.py`, `test.py`, `analyze.py` and `run.py`.
- Every number in this plan lives in `config.yaml` (section 15). Code reads it from there. Write plain decimals: YAML reads `3e-4` as text.
- One CPU thread per process (`torch.set_num_threads(1)`). Same seed gives the same result, including after stopping and resuming.
- Every script skips work that is already finished, so a stopped run can be started again.
- Do not change a rule in sections 8–11 to fit the results. If a rule cannot be carried out as written, stop and report it.

---

## 0. What was built, and what changed after stage 0 (2026-12-12)

Built in two folders with identical code: `Critic-Experiment-Pendulum-v3.0/` and `Critic-Experiment-LunarLander-v3.1/`. They differ only in `config.yaml`: the data, the InFeR strengths and the number of task points. Where this plan says Pendulum, v3.1 does the same on LunarLander (v1.2's buffer, 19,980 usable transitions; v2's LunarLander critics in check 7).

Stage 0 showed two things, fixed before any full run:

| Problem | Change |
|---|---|
| The score (mean of T1-T3) did not see the loss in v2's Pendulum critics: T1 was too easy and T3 did not separate any critic | The score is T2 alone (section 6). T1, T3 and T4 are still run and recorded. 10,000 steps; 256 task points on Pendulum, 1,024 on LunarLander |
| InFeR at the paper's values (beta 100, alpha 0.1) did not keep SRank up | Strengths set per arm and environment (section 5), chosen on seed 99 |

These were chosen by trying versions and keeping what worked (the test on v2's critics, InFeR on seed 99). Seed 99 is used nowhere else; v2's critics are used only in check 7, so check 7 is no longer an independent test of the score.

Three points the plan left open or could not be followed as written:
- **B3** uses the *largest* rank whose SRank is at or below A1's level (the smallest such rank is always 1).
- **B2** also exempts the output-layer norm from the side-effect check, because the edit changes it by design.
- **T3** trains on all usable transitions and is scored on the measurement points.

---

## 1. Question

In a critic trained offline by TD learning, are these two properties **causes of**, or **related to**, its loss of plasticity?

1. **Scale:** growth of the weights, the hidden features and the output (Q values).
2. **Rank collapse:** fall in the number of independent directions the hidden features span (SRank).

Each property is judged on three kinds of evidence:

| Part | Asks | How |
|---|---|---|
| A. Necessity | If the property is stopped during training, does the loss go away? | 2×2 of training changes (section 8) |
| B. Sufficiency | If a new critic is given the property, does it lose plasticity? | one edit per property on new critics (section 9) |
| C. Relatedness | Across all critics, does the property move with plasticity in every condition, beyond training time? | analysis of all tested critics (section 10); no runs of its own |

Out of scope: fixes, actors, online training, Cal-QL and IQL.

## 2. Background

- **v1** (Cal-QL and IQL, Pendulum and LunarLander): critics already show heavy plasticity loss at 250k offline updates by v1's probes. More offline training did not lower the online end point in 3 of 4 settings.
- **v2.2** (plain TD critic, LunarLander): the same early loss (0.077 vs. 0.023 at 10k) **without** rank collapse (SRank about 165 vs. 170 for new critics), with small Q values (about −3 to −8), but with output-layer weights growing 9–17×. Shrinking only the output layer closed more than 100% of the gap in all 3 seeds; rebalancing layer sizes with predictions unchanged closed 8–21%. This is why v3 locates the loss (output-layer reset), adds a task that doesn't require keeping predictions (T4), and adds the output-layer edit (B4).
- **v2** (plain TD critic, Pendulum):
  - The loss happens within the first 10,000 updates (score 0.111 vs. 0.030 for new critics), then partly recovers (about 0.07 by 50,000).
  - In the same window, SRank falls from about 163 to about 65, the layer-2 linearized share rises from 0.04 to 0.43, and weight norm and |Q| grow.
  - Scaling a critic's weights down closes about half of the learning-test gap and nearly all of v1's probe gap. Scaling weights up reproduces the probe loss.
  - v1's probes are mostly scale meters.
  - Rank was never manipulated cleanly.
- **Literature:**
  - Lyle et al. 2024 (*Disentangling the causes of plasticity loss*): weight norm and other changes correlate naturally during training, so they must be manipulated separately.
  - Lyle et al. 2024 (*Normalization and effective learning rates*): parameter norm growth equals a decaying effective learning rate.
  - Gulcehre et al. 2022: the rank–performance link disappears across broad sweeps, and bootstrapping alone does not explain rank collapse.
  - Lewandowski et al. 2024: rank can fall without plasticity loss.
  - Lyle et al. 2022 (InFeR): a regularizer that keeps features close to their starting values preserves capacity.

## 3. Terms

| Term | Meaning |
|---|---|
| New critic | freshly initialised, never trained. New critic *s* = QNetwork built after `torch.manual_seed(s)` |
| Run | one training of one critic: one arm, one seed |
| Arm | one training condition in Part A: A1–A4 |
| ρ (reward scale) | the factor rewards are multiplied by in training: 1 or 0.01 |
| Test points | 1,024 fixed usable transitions on which everything is measured. The tasks use the first 256 of them (Pendulum) or all (LunarLander) |
| Task | one of T1-T4: a new thing the critic must learn (section 6). T2 gives the score |
| Normalized error e(t) | the task's error at step t divided by its error at step 0 |
| Score | the plasticity score (section 6); higher is worse |
| Matched new critics | the 10 new critics tested at the same ρ as the critic being judged |
| Gap | a critic's score minus the median score of its matched new critics |
| Worst checkpoint | the A1 checkpoint with the highest mean score over the 3 seeds |
| Lost plasticity | score above all 10 matched new critics |

## 4. Setup

### Data
- Pendulum-v1, v1.1's buffer (20,000 transitions). Copy it to `data/pendulum_offline_buffer.npz`. It is not in git (`.gitignore` has `**.npz`), so add it with `git add -f` or attach it on Kaggle.
- Usable transitions as in v2: the episode truly ended there, or the next row continues the same episode, so the next action is known. Expected count: 19,900.

### Critic and training (all arms)

| Setting | Value |
|---|---|
| Network | v1/v2 `QNetwork`: (state, action) → 256 → 256 → 1, ReLU |
| Target | `ρ·r + 0.99·(1 − done)·Q_target(s', a')`, where `a'` is the next action in the data |
| Loss | mean squared error (plus the InFeR term in A3 and A4) |
| Optimizer | Adam, learning rate 3e-4 |
| Batch | 256 usable transitions, drawn with `torch.Generator().manual_seed(1000 + seed)` |
| Target network | soft update, tau 0.005 |
| Length | 50,000 updates |
| Checkpoints | 500, 1,000, 2,000, 5,000, 10,000, 25,000, 50,000: network, target, optimizer, InFeR heads (if any), random state |
| Seeds | 0, 1, 2. Run seed *s* starts from new critic *s* |
| Divergence | if mean \|Q\| on the usable data > ρ·max\|r\| / (1 − 0.99), stop, mark the run diverged, leave it out |

### Training log (every 500 updates, cheap)
TD loss, TD loss / ρ², mean Q, mean |Q|, weight norm of each layer, SRank of layer 2 (on the test points). This gives dense curves without extra tests.

## 5. Arms (Part A)

| Arm | ρ | Hidden-weight projection | InFeR |
|---|---|---|---|
| A1 plain | 1 | no | no |
| A2 scale held | 0.01 | yes | no |
| A3 rank kept | 1 | no | yes |
| A4 both | 0.01 | yes | yes |

### Holding scale (A2, A4)
Two parts, each targeting one route by which scale grows:
1. **Output scale:** ρ = 0.01, so Q stays near −4, not −400.
2. **Hidden scale:** after every optimizer step, for each of the two hidden layers, rescale the joint vector [W, b] to its norm at initialization. The output layer is left free so the critic can still fit its values. The target network is updated as usual.
   - This is the projection idea from Lyle et al.'s Normalize-and-Project, without a normalization layer, which would also revive dormant units and so change a second property.

### Keeping rank up (A3, A4): InFeR (Lyle et al. 2022)
- Add k = 10 auxiliary linear heads g_i on the layer-2 features. They are initialised with `torch.manual_seed(2000 + seed)`.
- Keep a frozen copy of the network and heads at initialization (θ₀).
- Extra loss, on each training batch: `α · Σ_i mean[(g_i(x; θ) − β·g_i(x; θ₀))²]`.
- The heads are used only in training. Tested critics are the QNetwork alone.

**Strengths.** The paper's values (β = 100, α = 0.1, from Atari) did not keep SRank up. These were chosen on seed 99 to meet, at 10,000 and 50,000 updates, SRank at least 80% of new critics' and TD loss at most 1.5× A1's:

| | A3 | A4 |
|---|---|---|
| Pendulum | β = 10, α = 1000 | β = 10, α = 0.1 |
| LunarLander | β = 1, α = 0.01 | β = 1, α = 0.01 |

- One seed, and some pass only narrowly.
- On Pendulum, A3's strength also shrinks the features (mean ‖h₂‖ about 46 against A1's 158 at 50,000), so by section 8 A3 is expected to count as **confounded**.
- On LunarLander, A1 itself barely loses rank, so A3 has little to prevent.

## 6. The plasticity test

Run on one saved or edited critic. It always uses a **copy** with a **fresh Adam**, with no projection and no InFeR, so the test is identical for every critic.

### Test points
- **Measurement points:** 1,024 usable transitions drawn with `torch.Generator().manual_seed(0)`. All of section 7 is measured on these.
- **Task points:** the first 256 of them on Pendulum, all 1,024 on LunarLander. (On LunarLander, 256 points leave new critics at zero error.)
- Train in batches of 256, drawn with `torch.Generator().manual_seed(1234)` (the same batches for every critic). Train for 10,000 steps. Record the error on all task points every 25 steps.

### The tasks
Each task's size scales with the critic's ρ, so a critic trained on small rewards is tested on equally small new tasks, and is compared with new critics tested at the same ρ.

| Task | Target for the copy | Role |
|---|---|---|
| T1 smooth | `Q₀(s,a) + ρ·u(s,a)`, where `u` = the output of a frozen random QNetwork (seed 901), standardized over the task points to mean 0 and std 1 | recorded |
| T2 rough | `Q₀(s,a) + ρ·sin(100000·v(s,a))`, where `v` = a frozen random QNetwork (seed 902) | **the score** |
| T3 TD re-learning | TD learning (target network, tau 0.005) on all usable transitions with reward `ρ·(r + b(s,a))`, where `b` = a frozen random QNetwork (seed 903) standardized to std = std of r on the usable data. Scored against the reference `ρ·Q_ref` | recorded |
| T4 replace | `mean(Q₀) + ρ·w(s,a)`, where `w` = a frozen random QNetwork (seed 904), standardized over the task points to mean 0 and std 1. The critic's current shape is **replaced**, not kept | read separately (section 11) |

- `Q₀` is the tested critic's own output before the test, held fixed.
- **Reference Q_ref (made once, in the prep step):**
  - New critic seed 999, trained exactly like A1 (ρ = 1) on reward `r + b`, for 100,000 updates.
  - Because the target uses the data's next action, the TD solution is linear in the reward, so the reference for ρ = 0.01 is exactly `0.01·Q_ref`.
  - Saved as `data/t3_reference.pt`.
- **Error:**
  - T1, T2, T4: mean squared error to the target on the task points.
  - T3: mean squared error between the copy's output and `ρ·Q_ref` on the task points.
  - e(t) = error(t) / error(0).

### Learning rate
- Run T2 at 3e-5, 1e-4, 3e-4, 1e-3 and 3e-3.
- The best rate is the one with the lowest T2 final error; a run that becomes non-finite counts as infinite.
- Run T1, T3 and T4 at that best rate.

### Scores (all saved)
- **AUC** of a task = mean of e(t) over all recorded steps from 25 to 10,000.
- **Final** of a task = median e(t) over steps 9,500–10,000.
- **Score = the final of T2.** This is the primary measure used by every rule.
- T1 and T3 are reported and used by no rule. **T4** is judged separately (section 11) against the matched new critics' T4 AUCs.
- Also saved: each task's AUC and final, and the best learning rate.

### Secondary score
T2 at an absolute size (amplitude 1, whatever ρ is), at the best rate. Saved as `t2_abs_final`. It shows whether scale-held critics win only because their tasks are small. It is not used by the rules.

### Baselines
New critics seeds 0–9, each tested twice: at ρ = 1 and at ρ = 0.01. That's 20 tests, and they give the matched new critics for every comparison.

## 7. Measurements

Taken on every tested critic, before the test, on the measurement points (a 256-point subset for the NTK).

| Group | Measure |
|---|---|
| Scale | weight norm ([W, b]) of each layer and in total; mean ‖h₁‖ and mean ‖h₂‖ (feature size); mean Q, std Q, mean \|Q\| |
| Rank | SRank (δ = 0.01) of layer 1 and layer 2 features; entropy effective rank (Roy and Vetterli) of both |
| Units (for reference) | dead, dormant (τ = 0.1) and linearized shares per layer (v2 definitions) |
| Effective learning rate | during the first 100 steps of T1 at learning rate 3e-4: mean of ‖Δθ_l‖ / ‖θ_l‖ per layer and for all parameters |
| NTK | per-example gradients of Q with respect to all parameters on the 256-point subset (`torch.func` `vmap` + `grad`), K = J Jᵀ (256 × 256). Save the eigenvalues, the trace, the largest eigenvalue, the entropy effective rank, and the count of eigenvalues above 1e-3 × the largest |

## 8. Part A: necessity

### Runs
4 arms × 3 seeds = 12 runs. Test every checkpoint: 12 × 7 = 84 critics. Step 0 of each run is new critic *s*, already among the baselines (tested at ρ = 1 for A1/A3 and ρ = 0.01 for A2/A4).

### Manipulation checks
Checked at the worst checkpoint and at 50,000, on the seed mean.

| Arm | On target (must hold, else "not carried out") | Off target (recorded; if broken, the arm's result is marked "confounded") |
|---|---|---|
| A2, A4 | mean \|Q\| ≤ 0.05 × A1's at the same checkpoint, **and** mean ‖h₂‖ ≤ 2 × the new critics' | layer-2 SRank within 0.75–1.33 × A1's (A2 only) |
| A3, A4 | layer-2 SRank ≥ 0.8 × the new critics' mean | mean \|Q\| and mean ‖h₂‖ within 0.75–1.33 × A1's (A3 only) |
| All | TD loss / ρ² at 50,000 ≤ 1.5 × A1's | – |

### Rules
- **An arm prevents the loss** if, at the worst checkpoint **and** at 50,000, in all 3 seeds, it closes at least 50% of the same seed's A1 gap. Each arm's gap is measured against its own matched new critics.
- **Effect sizes,** as a share of A1's gap at the worst checkpoint and at 50,000, seed means with the range over seeds:
  - scale effect = mean of (A1 − A2) and (A3 − A4)
  - rank effect = mean of (A1 − A3) and (A2 − A4)
  - interaction = (A1 − A2) − (A3 − A4)
- **Necessity verdict for each property:**
  - **yes** if its single arm (A2 for scale, A3 for rank) prevents the loss.
  - **jointly** if only A4 prevents it.
  - **no** otherwise.

### Where the loss sits: output-layer reset
- For every run, at the 10,000 and 50,000 checkpoints (fixed in advance; 10,000 was the worst point in v2 on both environments), also test a copy whose **output layer** [W, b] is replaced by a new critic's (built after `torch.manual_seed(3000 + seed)`). The hidden layers are kept as trained.
- 12 runs × 2 checkpoints = **24 extra tests**. IDs end in `_headreset`.
- Because the new output layer predicts close to 0, this copy learns the offsets from near-zero predictions with the trained hidden layers. It shows whether the hidden layers themselves can still learn.
- **Rule**, on the share of the critic's gap that the reset closes (seed mean, per checkpoint):
  - **≥ 50%:** the loss sits mainly in the **output layer and its predictions**. Rank collapse and hidden-layer scale (properties of the hidden layers) cannot be its main cause.
  - **< 20%:** the loss sits mainly in the **hidden layers**.
  - **in between:** both.
- Reported for every arm, so it also shows where each arm's remaining loss sits.

### Timing (A1 only)
For each seed, report the first checkpoint at which:
1. the critic has lost plasticity
2. layer-2 SRank < 0.8 × the new critics' mean
3. mean ‖h₂‖ > 2 × the new critics' mean

A cause must come before, or with, the effect.

## 9. Part B: sufficiency

### Critics
New critics seeds 10, 11, 12 (held out: used nowhere else). Each is tested unedited at ρ = 1, then with each of four edits: 3 + 12 = 15 critics.

### Levels
One level per edit: **A1's seed mean at the worst checkpoint.** Part B therefore runs after Part A (section 12).

### Edits
| Edit | How | Function |
|---|---|---|
| B1 feature scale | layer 1 [W, b] × a; layer 2 W × b_s and bias × a·b_s; output W × 1/(a·b_s). Choose a and b_s so mean ‖h₁‖ and mean ‖h₂‖ equal A1's levels | exactly unchanged (ReLU passes positive scaling) |
| B2 output scale | output layer [W, b] × k, with k chosen so std Q equals A1's level | multiplied by k; hidden layers unchanged |
| B3 rank | replace layer-2 W with its rank-r truncated SVD, r the smallest giving layer-2 SRank ≤ A1's level; then rescale W to its original Frobenius norm | changed slightly; scale kept |
| B4 output-layer weights | layer 2 [W, b] × 1/c; output W × c (output bias unchanged). Choose c so the output layer's weight norm equals A1's level | exactly unchanged |

- **B1 and B4 are mirror images,** both with predictions unchanged:
  - B1 gives big hidden features and small output-layer weights.
  - B4 gives small hidden features and big output-layer weights.
- Together with B2 (big predictions), they split "scale" into three: hidden features (B1), output-layer weights (B4) and predictions (B2).

### Edit checks
- The targeted measure must be within ±10% of the level.
- The other properties must be within ±25% of the unedited critic. Exceptions, because the edits change them by design: hidden-feature size for B4, output-layer norm for B1.
- B1's and B4's outputs must match the unedited critic's (largest relative difference < 1e-5).
- If a check fails, report the edit as "not carried out".

### Rule
**Sufficient** if, in all 3 critics, the edited critic has lost plasticity (above all 10 matched new critics), **and** its gap is at least 50% of A1's gap at the worst checkpoint.
- For scale, the verdict is "yes" if B1, B2 or B4 passes; record which, since each points to a different part of scale.

## 10. Part C: relatedness (analysis only)

### Data
Every tested critic: 84 (Part A) + 24 (output-layer resets) + 15 (Part B) + 20 (baselines) = 143. The resets enter the model with their own indicator.

### 1. Within-trajectory tracking
- For each arm and seed, take the 8 points (step 0 + 7 checkpoints).
- Compute the Spearman correlation between the score and each of: log mean ‖h₂‖, log mean |Q|, layer-2 SRank, log effective learning rate, NTK effective rank.
- Average the correlations over seeds within each arm.

### 2. Mixed model (statsmodels `MixedLM`, seed as random intercept)
- Model: `score ~ log_feat2 + log_absQ + srank2 + log_elr + log1p(step) + C(arm)`, on all 96 trained or edited critics plus the baselines. Predictors are standardized.
- Report each coefficient with its 95% interval.

### 3. Edits on the same line
Predict Part B critics' scores from the model fitted without them. Report predicted vs. actual.

### Rule
A property is **related** if:
- its average within-trajectory correlation has the expected sign (scale +, SRank −) and |value| ≥ 0.5 in at least 3 of the 4 arms, with no arm significantly of the opposite sign; **and**
- its mixed-model coefficient has the expected sign with an interval excluding 0.

A property that only separates new critics from trained ones does not count.

### Possible link (reported, no verdict)
Does a model using only the NTK summaries (trace, largest eigenvalue, effective rank) fit the scores better (AIC) than one using scale and rank? If so, the two candidates act through the NTK.

## 11. Conclusions

For each property (scale, and its two forms; rank):

| Necessary (A) | Sufficient (B) | Related (C) | Conclusion |
|---|---|---|---|
| yes | yes | yes | a cause |
| jointly | yes | yes | a cause together with the other property |
| no | yes | yes | can cause the loss; other routes exist here |
| yes / jointly | no | yes | a contributor that needs another factor |
| no | no | yes | a marker of plasticity, not a cause |
| no | no | no | not involved |

An arm or edit "not carried out" gives no verdict for that part. "Confounded" results are reported with that label and are not read as evidence about one property alone.

### Two readings that qualify the table

**Where the loss sits** (output-layer reset, section 8):
- If the loss sits mainly in the **output layer**, rank collapse and hidden-layer scale cannot be its main cause, whatever Parts A–C say. Say so above the table.
- If it sits mainly in the **hidden layers**, the output-layer parts of scale (B2, B4) cannot be.

**Keeping vs. learning** (T4):
- Trained critics have **lost plasticity on the score (T2) but not on T4** (T4 AUC within the matched new critics' range): part of the measured loss is the burden of keeping the current predictions while adding something new, not a lost ability to learn. Report this with every conclusion.
- Trained critics are **worse on T4 too:** the loss is a general loss of the ability to learn.

**Which part of scale** (Part B):
- Only B1 passes: hidden-feature size matters.
- Only B4 passes: output-layer weight size matters.
- Only B2 passes: the size of the predictions matters, not where the weights sit.

## 12. How to run (Kaggle)

`run.py` takes one mode. Every mode skips finished work, and works out how many processes to use as `os.cpu_count()` (one thread each).

| Order | Notebook | Command | Does | Expected wall time (4 cores) |
|---|---|---|---|---|
| 0 | Prep | `python run.py --prep` | checks the data; makes `t3_reference.pt` (section 6) | about 10 min |
| 1 | Seed 0, Seed 1, Seed 2 (at the same time) | `python run.py --seed N --from <prep output>` | trains A1–A4 for that seed **in parallel** (one process each); then tests its 28 checkpoints and 8 output-layer resets (36 critics) with a process pool | about 1 hour each |
| 1 | Baseline (at the same time) | `python run.py --baseline --from <prep output>` | tests new critics 0–9 at ρ = 1 and ρ = 0.01, and new critics 10–12 unedited (23 critics) | about 30 min |
| 2 | Combine | `python run.py --combine --from <all outputs>` | finds the worst checkpoint and A1's levels; builds and checks the 12 Part B edits; tests them; runs Parts A–C analysis; writes the results | about 15 min + analysis |

- Within a seed notebook: train all arms first, then test. Don't overlap the two.
- Run every notebook that tests critics on the **same Kaggle machine type**: scores differ slightly between machines.
- Size: 12 training runs + 1 reference run; 143 tested critics (about 3–5 minutes each).
- Wall total: about 1.5–2 hours on 4 cores. These times are estimates from this machine, not measured on Kaggle.
- A Kaggle cell like v2.2's: find the code under `/kaggle/input`, copy it to `/kaggle/working`, then run `run.py` with the mode's arguments.

## 13. Stage 0 checks (before the full run)

Write `check.py`. All must pass:

1. Pendulum data gives 19,900 usable transitions.
2. The same seed run twice gives identical checkpoints; stopping and resuming does too.
3. Hidden-weight projection keeps each hidden layer's [W, b] norm equal to its starting value (relative error < 1e-6) after 100 updates.
4. InFeR's extra loss falls during a 2,000-update trial, and the heads are not saved into the tested QNetwork.
5. Edits B1 and B4 leave outputs unchanged (largest relative difference < 1e-5). B2 multiplies them by k. B3 hits the target SRank within ±10%. B4 hits the target output-layer norm within ±10%.
6. T3 reference: a second reference made with seed 998 agrees with seed 999's on the test points (correlation > 0.99, relative MSE < 1%).
7. Test sanity: new critics 0–2 score within the same range (largest at most 1.5× smallest). v2's 100k plain critics (`../../Critic-Performance-Experiment-v2/.../checkpoints/`) score worse than all three at ρ = 1.
8. The effective learning rate of a B1-edited critic (feature scale × 4) is lower than its unedited version's.
9. The NTK of a small network matches one built from finite-difference gradients (relative error < 1e-3).
10. Output-layer reset: the reset copy keeps the hidden layers' weights exactly and its output layer matches new critic 3000 + seed's.
11. T4 sanity: new critics 0–2 give T4 AUCs in a similar range to each other; T4's step-0 error equals the variance of (Q₀ − target).
12. Timing: one plasticity test takes under 4 minutes on the machine used. Report the time per training update for each arm.

Write the results to `results/stage0/report.txt`.

## 14. Outputs

```
results/
  tests/<id>.json          one per tested critic: scores, every measurement, NTK eigenvalues, edit/manipulation checks
  train_logs/<arm>_seed<N>.csv
  tests.csv                one row per tested critic
  summary.md               Parts A, B, C, the conclusions table, the checks
  plots/
    trajectories.png       per arm: score, mean ‖h₂‖, |Q|, layer-2 SRank, effective LR, NTK effective rank vs updates (log x), one line per seed, grey band = matched new critics' range
    part_a.png             score per arm at the worst checkpoint and at 50k, seed points + mean
    part_b.png             unedited vs edited score per critic, A1 worst-checkpoint score as a line
    part_c.png             score vs each property, all critics, coloured by arm, edits marked
    localization.png       per arm, at 10k and 50k: score of the critic, of its output-layer reset, and the matched new critics' range
    t4.png                 per arm and checkpoint: score vs T4 AUC, with the new critics' ranges
```

IDs: `<arm>_seed<N>_<updates>` (e.g. `A2_seed1_5000`), `<arm>_seed<N>_<updates>_headreset`, `new_seed<N>_rho<1|0.01>`, `edit_<B1|B2|B3|B4>_seed<N>`, `new_seed<N>_heldout`.

## 15. config.yaml

```yaml
threads: 1
data: data/pendulum_offline_buffer.npz
network: {hidden_dim: 256}
train:
  gamma: 0.99
  lr: 0.0003
  batch_size: 256
  tau: 0.005
  updates: 50000
  checkpoints: [500, 1000, 2000, 5000, 10000, 25000, 50000]
  log_every: 500
  seeds: [0, 1, 2]
  batch_seed_offset: 1000
arms:
  A1: {rho: 1.0,  project: false, infer: false}
  A2: {rho: 0.01, project: true,  infer: false}
  A3: {rho: 1.0,  project: false, infer: true, beta: 10.0, alpha: 1000.0}   # LunarLander: 1.0, 0.01
  A4: {rho: 0.01, project: true,  infer: true, beta: 10.0, alpha: 0.1}      # LunarLander: 1.0, 0.01
infer:
  heads: 10
  head_seed_offset: 2000        # beta and alpha are set per arm, above
test:
  n_points: 1024
  task_points: 256              # LunarLander: 1024
  point_seed: 0
  batch_size: 256
  batch_seed: 1234
  steps: 10000
  record_every: 25
  final_window: [9500, 10000]
  learning_rates: [0.00003, 0.0001, 0.0003, 0.001, 0.003]
  t1_seed: 901
  t2_seed: 902
  t2_scale: 100000.0
  t3_seed: 903
  t3_reference_seed: 999
  t3_check_seed: 998
  t3_reference_updates: 100000
  t4_seed: 904
  rhos: [1.0, 0.01]
localize:
  checkpoints: [10000, 50000]
  head_seed_offset: 3000
  output_layer_fraction: 0.5    # reset closes >= this share of the gap: loss mainly in the output layer
  hidden_layer_fraction: 0.2    # reset closes < this share: loss mainly in the hidden layers
measure:
  dormant_tau: 0.1
  srank_eps: 0.01
  ntk_points: 256
  elr_steps: 100
  elr_lr: 0.0003
baseline:
  new_seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  heldout_seeds: [10, 11, 12]
rules:
  prevent_fraction: 0.5         # Part A: share of A1's gap an arm must close
  suff_fraction: 0.5            # Part B: share of A1's gap an edit must reach
  scale_q_fraction: 0.05        # A2/A4: |Q| at most this share of A1's
  feat_max_ratio: 2.0           # A2/A4: ||h2|| at most this times new critics'
  srank_min_fraction: 0.8       # A3/A4
  off_target_band: [0.75, 1.33]
  td_max_ratio: 1.5
  edit_target_tol: 0.10
  edit_other_tol: 0.25
  related_min_corr: 0.5
  related_min_arms: 3
```

## 16. Files

```
Critic-Experiment-Pendulum-v3.0/
  PLAN.md
  config.yaml
  data/              pendulum_offline_buffer.npz, t3_reference.pt
  networks.py        QNetwork (from v2.1) + InFeR heads
  data.py            dataset, usable rows, test points (from v2.1)
  measures.py        scale, rank, unit shares, effective LR, NTK
  train.py           one run: --arm --seed (projection, ρ, InFeR)
  plasticity.py      the test: T1–T4, learning-rate choice, scores
  edits.py           Part B edits (B1–B4) and their checks; output-layer reset
  test.py            measure + test saved/new/edited/reset critics -> results/tests/
  analyze.py         Parts A, B, C, conclusions, plots, summary.md
  check.py           stage 0
  run.py             --prep | --seed N | --baseline | --combine
  requirements.txt   torch, numpy, scipy, pandas, statsmodels, matplotlib, pyyaml
```

## 17. Limits

- One environment (LunarLander replication is a possible next step: the 2×2 only, 3 seeds, checkpoints 2k/10k/50k).
- One critic type (plain TD on the data's own next actions), 3 seeds, one level per edit.
- Holding scale combines two routes (output and hidden). If A2 passes, B1 vs. B2 says which matters; Part A alone does not.
- InFeR may change things besides rank; the off-target checks record this but cannot rule out every side effect.
- Rank truncation (B3) changes the function slightly; the edit checks keep scale fixed but not the outputs.
- B1 and B4 each change two things in opposite directions (hidden-feature size and output-layer size). Only the pair together separates them.
- The output-layer reset changes the predictions to near zero, so it also removes the burden of keeping them. T4 is what separates the two.
- The output-layer reset is done at 10k and 50k only, not at every checkpoint.
- 50,000 updates covers the onset, the worst point and the plateau seen in v2; behaviour beyond that is not tested.

## 18. Where the design comes from

| Part | Source |
|---|---|
| Plain TD critic, early loss, checkpoint range | v2.1 results |
| Separate manipulation of correlated properties | Lyle et al. 2024, *Disentangling the causes of plasticity loss* |
| Weight-norm projection; effective learning rate | Lyle et al. 2024, *Normalization and effective learning rates in RL* (NaP) |
| InFeR | Lyle, Rowland and Dabney 2022, *Understanding and preventing capacity loss in RL* |
| SRank | Kumar et al. 2021 |
| Rank not reliably tied to performance or plasticity | Gulcehre et al. 2022; Lewandowski et al. 2024 |
| NTK as a plasticity diagnostic | the NTK-spectrum line of work on trainability (e.g. Lyle et al. 2025) |
| Chosen here | the three-part design, the tasks and score, matched-ρ baselines, function-preserving feature-scale edit, rank truncation edit, all thresholds |