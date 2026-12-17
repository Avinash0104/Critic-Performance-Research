# Critic Plasticity Experiment v3: Plan

Written 2026-12-12, cut down and renamed 2026-12-16. Folders: `Critic-Experiment-Pendulum-v3.0/` and `Critic-Experiment-LunarLander-v3.0/` (identical code; `config.yaml` differs).

**Status:** the code follows this plan. It has **not** been run in full. The saved results in each `results/v3_<env>/` folder come from the earlier, larger version (git commit `cde945b`), which used different names (section 13).

## 1. Question

In a critic trained offline by TD learning, is **scale** a cause of its loss of plasticity, or related to it? Scale means the size of the weights, the hidden features and the output (Q values).

| Evidence | Asks | How |
|---|---|---|
| Training | If scale is held down while the critic trains, does the loss go away? | two training setups (section 7) |
| Edits | If a new critic is given large scale, does it lose plasticity? | three edits (section 8) |
| Tracking | Does scale rise and fall with the loss, beyond training time? | analysis of all tested critics (section 9) |

Where the loss sits is located by giving trained critics a new output layer (section 7).

Out of scope: rank collapse, fixes, actors, online training, Cal-QL and IQL. Rank was **not** shown to be harmless; it was never tested cleanly.

## 2. Terms

| Term | Meaning |
|---|---|
| New critic | freshly initialised, never trained. New critic *s* = QNetwork built after `torch.manual_seed(s)` |
| Setup | one way of training: `plain` or `scale_held` |
| Run | one training of one critic: one setup, one seed |
| ρ (reward scale) | the factor rewards are multiplied by in training: 1 or 0.01 |
| Test points | 1,024 fixed usable transitions on which everything is measured. The tasks use the first 256 (Pendulum) or all (LunarLander) |
| Score | final error on `add_and_keep` (section 5); higher is worse |
| Matched new critics | the 10 new critics tested at the same ρ as the critic being judged |
| Gap | a critic's score minus the median score of its matched new critics |
| Worst checkpoint | the `plain` checkpoint with the highest mean score over the 3 seeds |
| Lost plasticity | score above all 10 matched new critics |

## 3. Data and critic

- Pendulum: v1's buffer (20,000 transitions, 19,900 usable). LunarLander: v1's buffer (19,980 usable). Each is in the folder's `data/`.
- A transition is usable if the episode truly ended there, or the next row continues the same episode, so the next action is known.

| Setting | Value |
|---|---|
| Network | (state, action) → 256 → 256 → 1, ReLU |
| Target | `ρ·r + 0.99·(1 − done)·Q_target(s', a')`, where `a'` is the next action in the data |
| Loss | mean squared error |
| Optimizer | Adam, learning rate 3e-4 |
| Batch | 256 usable transitions, drawn with `torch.Generator().manual_seed(1000 + seed)` |
| Target network | soft update, tau 0.005 |
| Length | 50,000 updates |
| Checkpoints | 500, 1,000, 2,000, 5,000, 10,000, 25,000, 50,000 |
| Seeds | 0, 1, 2. Run seed *s* starts from new critic *s* |
| Divergence | if mean \|Q\| on the usable data > ρ·max\|r\| / (1 − 0.99), stop, mark the run diverged, leave it out |

A training log every 500 updates records TD loss, TD loss / ρ², mean Q, mean |Q| and the weight norm of each layer.

## 4. Training setups

| Setup | ρ | Hidden weights held | What it is for |
|---|---|---|---|
| `plain` | 1 | no | produces the loss of plasticity that everything else studies |
| `scale_held` | 0.01 | yes | stops scale growing while the critic trains |

`scale_held` closes two routes by which scale grows:
1. **Output scale:** ρ = 0.01 keeps Q small.
2. **Hidden scale:** after every optimizer step, the joint vector [W, b] of each hidden layer is rescaled to its starting norm. The output layer is left free so the critic can still fit its values.

## 5. The plasticity test

Run on a **copy** of one critic with a **fresh Adam**, the same for every critic. Train in batches of 256 drawn with `torch.Generator().manual_seed(1234)`, for 10,000 steps, recording the error on all task points every 25 steps. `Q₀` is the critic's own output before the test, held fixed. Task sizes scale with the critic's ρ.

| Task | Target | What it is for |
|---|---|---|
| `add_and_keep` | `Q₀ + ρ·sin(100000·v(s,a))`, `v` a frozen random QNetwork (seed 902) | **the score**: learn something new while keeping old predictions |
| `replace_pattern` | `mean(Q₀) + ρ·w(s,a)`, `w` a frozen random QNetwork (seed 904), standardized to mean 0, std 1 | learn something new without keeping the old pattern |

- The error is the mean squared error to the target, divided by the error at step 0.
- **Learning rate:** run `add_and_keep` at 3e-5, 1e-4, 3e-4, 1e-3 and 3e-3; take the rate with the lowest final error. `replace_pattern` runs at that rate.
- **Final** = median error over steps 9,500–10,000. **AUC** = mean error over all recorded steps.
- **Full-size score** (`keep_full_size_final`): `add_and_keep` with a pattern of size 1 whatever ρ is, to see whether scale-held critics win only because their tasks are small.
- **Baselines:** new critics 0–9, each tested at ρ = 1 and ρ = 0.01.

## 6. Measurements

On every tested critic, before the test, on the test points:

| Group | Measure |
|---|---|
| Scale | weight norm ([W, b]) of each layer and in total; mean ‖h₁‖ and mean ‖h₂‖; mean Q, std Q, mean \|Q\| |

## 7. Training and the new output layer

**Runs:** 2 setups × 3 seeds = 6 runs; every checkpoint is tested (42 critics).

**Did `scale_held` hold scale?** Checked at the worst checkpoint and at 50,000, on the seed mean. It must have mean |Q| ≤ 0.05 × `plain`'s, mean ‖h₂‖ ≤ 2 × the new critics', and TD loss / ρ² at 50,000 ≤ 1.5 × `plain`'s. Otherwise it is "not carried out".

**Necessary** if `scale_held` closes at least 50% of the same seed's `plain` gap, at the worst checkpoint and at 50,000, in all 3 seeds.

**New output layer.** At 10,000 and 50,000 updates, for every run, also test a copy whose output layer [W, b] is replaced by a new critic's (seed 3000 + run seed). Hidden layers are kept as trained. 12 extra tests. On the share of the gap closed (seed mean):
- **≥ 50%:** the loss sits mainly in the output layer and its predictions.
- **< 20%:** it sits mainly in the hidden layers.
- **In between:** both.

**Which part of the output layer: weights or old predictions?** The new output layer makes both small at once. Two more copies of each `plain` critic at 10,000 and 50,000 updates each make only one of them small. Hidden layers are kept as trained. A reading is given only if all 3 trained critics have lost plasticity.

| Version | Output weights | Old predictions | How |
|---|---|---|---|
| trained critic | large | large | as saved |
| `new_output_layer` | small | small | as above |
| `small_weights` | small | large (unchanged) | output layer [W, b] ÷ k, and the output is multiplied by the fixed number k. k makes the weight norm of W equal a new critic's (seed 3000 + run seed). k is not trained |
| `large_weights` | large | small | a new W drawn in the directions where the trained features vary least: take the units that are active on at least one test point, take the lower half of the singular directions of their features, draw W at random in that span (seed 3000 + run seed), and scale it to the trained W's norm. Bias from the new critic |

- **Checks:** `small_weights` leaves outputs unchanged (largest relative difference < 1e-5). `large_weights` has the trained weight norm (within 1%) and a spread of predictions at most 5% of the trained critic's. On the 12 saved `plain` critics of the earlier run the spread was about 1% or less.
- **"Learning returns"** means the version closes at least 50% of the trained critic's gap (seed mean, per checkpoint).

| Learning returns in `small_weights` | in `large_weights` | Reading |
|---|---|---|
| yes | no | large output weights cause the loss |
| no | yes | the loss is the burden of keeping large predictions |
| yes | yes | removing either one is enough |
| no | no | both have to be removed (if `new_output_layer` brings it back) |

`small_weights` works because each update step then moves the output k times further in proportion. `large_weights` is a hand-made weight pattern that training would not produce, so read its result with that in mind.

## 8. Edits

New critics 10, 11, 12 (used nowhere else), each tested unedited and with each edit (12 critics). One level per edit: `plain`'s seed mean at the worst checkpoint.

| Edit | How | Predictions |
|---|---|---|
| `big_features` | layer 1 [W, b] × a; layer 2 W × b_s, bias × a·b_s; output W × 1/(a·b_s), so mean ‖h₁‖ and ‖h₂‖ match the level | unchanged |
| `big_predictions` | output layer [W, b] × k, so std Q matches the level | multiplied by k |
| `big_output_weights` | layer 2 [W, b] × 1/c; output W × c, so the output weight norm matches the level | unchanged |

**Checks:** the targeted measure within ±10% of the level; the other scale measures within ±25% of the unedited critic (except those an edit changes by design); `big_features` and `big_output_weights` leave outputs unchanged (< 1e-5). Otherwise "not carried out".

**Sufficient** if, in all 3 critics, the edited critic has lost plasticity and its gap is at least 50% of `plain`'s.

## 9. Tracking

1. **Along each run:** Spearman correlation of the score with log ‖h₂‖ and log |Q|, over 8 points (new critic + 7 checkpoints), averaged over seeds.
2. **Mixed model** (seed as random intercept): `score ~ log_feat2 + log_absQ + log1p(step) + setup + new_output_layer`, predictors standardized.
3. **Edits on the same line:** predict the edited critics from the model fitted without them.

**Related** if the correlation has the expected sign (scale +) with |value| ≥ 0.5 in **both** setups, **and** the mixed-model coefficient has the expected sign with an interval excluding 0.

## 10. Conclusions

For scale as a whole, hidden features, and the output:

| Necessary | Sufficient | Related | Conclusion |
|---|---|---|---|
| yes | yes | yes | a cause |
| no | yes | yes | can cause the loss; other routes exist here |
| yes | no | yes | a contributor that needs another factor |
| no | no | yes | a marker of plasticity, not a cause |
| no | no | no | not involved |

Two readings qualify the table:
- **Where the loss sits:** if mainly in the output layer, hidden-layer scale cannot be its main cause. If mainly in the hidden layers, `big_predictions` and `big_output_weights` cannot be.
- **Keeping or learning:** if critics lose plasticity on `add_and_keep` but not on `replace_pattern`, part of the loss is the burden of keeping predictions.

## 11. How to run

| Order | Command | Does |
|---|---|---|
| 1 | `python run.py --seed N` (N = 0, 1, 2; at the same time) | trains both setups for that seed, then tests its 14 checkpoints and 8 changed copies |
| 1 | `python run.py --baseline` (at the same time) | tests new critics 0–9 at both ρ, and 10–12 unedited |
| 2 | `python run.py --combine --from <all outputs>` | builds, checks and tests the edits; runs the analysis; writes the results |

Each command skips finished work. Run all testing on the same machine type: scores differ slightly between machines. Size per environment: 6 training runs and 98 tested critics.

## 12. Outputs

```
results/
  tests/<id>.json      one per tested critic
  train_logs/<setup>_seed<N>.csv
  tests.csv, summary.md
  plots/  trajectories, training, edits, tracking, new_output_layer, replace_pattern
```

IDs: `<setup>_seed<N>_<updates>`, `..._new_output_layer`, `..._small_weights`, `..._large_weights`, `new_seed<N>_rho<1|0.01>`, `new_seed<N>_unedited`, `edit_<name>_seed<N>`.

## 13. Names used by the earlier run

| Now | In the saved results |
|---|---|
| `plain`, `scale_held` | A1, A2 |
| `add_and_keep`, `replace_pattern` | T2, T4 |
| new output layer | `headreset` |
| `big_features`, `big_predictions`, `big_output_weights` | B1, B2, B4 |

The new code does not read the earlier result files or checkpoint names.

## 14. Limits and changes still to design (not built)

- **Learning rates are too few.** Add 1e-5 and 1e-2.
- **`big_predictions` needs output weights far larger than any trained critic has**, so it is not a fair test. Shrinking trained critics would be.
- **`scale_held` is compared with new critics at ρ = 0.01, which also score badly.** Judge it on the full-size task with its own learning rate.
- **`replace_pattern` is not fair to trained critics**, which start much further from the target. Fix this or drop it.
- **Tracking has no weight-norm predictor**, and its mixed model did not fit on LunarLander.
- **With two setups, "related" now needs both**, and `scale_held` barely varies in scale by design. This rule may be too strict.
- One critic type, 3 seeds, one dataset per environment.
