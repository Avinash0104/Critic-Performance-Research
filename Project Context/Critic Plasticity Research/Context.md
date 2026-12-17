# Critic Plasticity Research — Project Context

> **State on 2026-12-16:** v1, v2 and v3 have all been run, and the experiments have stopped. Read "Main summary and conclusions" first. The research question and the description up to the v2 section are about v1.

## Main summary and conclusions

**Question across the project:** does a critic trained offline lose its ability to learn new things (plasticity), why, and does that limit later online improvement?

### The three experiments

| | What it did | What it found | How far to trust it |
|---|---|---|---|
| **v1** | Cal-QL and IQL on Pendulum and LunarLander: long offline training, then online fine-tuning from each checkpoint | Weight norm grows with offline training. More offline training did not lower the online end point in 3 of 4 settings (LunarLander IQL is the exception). | Weak on plasticity: its probes were unreliable (see the warning in the v1 section). |
| **v2** | Plain TD critic: watched cheap diagnostics, then changed one property at a time | Loses plasticity early in both environments, then partly recovers. Shrinking outputs helped most. Removing dead or linearized units did not clearly help. | Fairly good for what did not help. Its `summary.md` conclusion tables are wrong for an early loss. |
| **v3** | Plain TD critic: held scale down during training, edited new critics, changed the output layer of trained ones | Loss sits mainly in the output layer. What inside that layer causes it is not settled. | The strongest of the three, with the limits listed in its section. |

### Overall conclusions

1. **Offline-trained critics learn new things worse than new critics**, on both environments, in v2 and v3. The loss starts early.
2. **It sits mainly in the output layer and the size of its predictions.** v2: shrinking outputs removed all of the loss on LunarLander and about half on Pendulum. v3: a new output layer removed 70–95%.
3. **Dead units and rank collapse do not appear to explain it.** Removing dead or linearized units did not clearly help (v2). LunarLander critics lose plasticity without losing rank (first version of v3). Neither is shown to be harmless, and v3 no longer tests them.
4. **What inside the output layer causes it is not settled.** v3 tried to separate output weights from old predictions: LunarLander leans towards predictions, Pendulum does not, and one of the two tests was flawed.
5. **Lost plasticity has not been shown to limit online improvement.** Only v1 looked at this, and its plasticity measures were weak.

### The main open question

The tests in v2 and v3 ask a critic to **keep its old predictions while learning something new**. A critic with large predictions has more to keep. So it is not yet known whether trained critics have lost the ability to learn, or are held back by what they must remember. v3 tried to answer this and did not: its small-weights copy amounts to a learning-rate change, and its large-weights copy gave opposite results in the two environments.

### Where the experiments disagree

On LunarLander, v2's loss is worst at 10,000 updates and then shrinks; v3's keeps growing to 50,000. They used different tests. On Pendulum both partly recover.

---

## Research Question

This project studies **critic plasticity loss** in offline-to-online reinforcement learning: does a Q-network's ability to keep learning degrade the longer it's trained offline, and if so, does that degradation limit how much the agent can still improve once it's switched to online fine-tuning?

The question is split into two parts:

1. **Does the critic lose plasticity with progressively longer offline training?** — measured from plasticity diagnostics collected at every checkpoint of a long offline pretraining run, across multiple seeds.
2. **Does that lost plasticity limit subsequent online improvement?** — tested by branching an independent online fine-tuning run off of *every* saved offline checkpoint (not just the final one), so that online improvement can be measured as a function of how plastic the critic still was at the point branching began. Online improvement is then statistically correlated (Pearson/Spearman) against each checkpoint's plasticity metrics — that correlation is the actual test of the hypothesis.

Two backbones (**Cal-QL** and **IQL**) are run side by side on the same shared offline dataset and the same environment (`Pendulum-v1`), so the plasticity measurement suite itself — not the backbone comparison — is the primary deliverable; the backbones are there to show the phenomenon isn't an artifact of one specific algorithm.

---

## The Two Backbones

Both share the same actor/critic skeleton (`algorithms/networks.py`) but pretrain the critic in fundamentally different ways — which is itself part of why they're both included:

- **Cal-QL** (`algorithms/cal_ql.py`): a Tanh-Gaussian actor with twin Q critics. Offline, it adds a **CQL conservative penalty** (a logsumexp over Q-values at both policy-sampled and random out-of-distribution actions) so the critic doesn't overestimate actions far from the data. Cal-QL additionally **calibrates** that penalty against a Monte-Carlo return-to-go lower bound from the dataset, which is what lets it transition into online fine-tuning using the *exact same loss function* — nothing about the objective changes between phases.
- **IQL** (`algorithms/iql.py`): same actor/critic skeleton, plus a separate state-value network `V(s)`. `V` is fit by **expectile regression** against Q, so it never has to query Q at out-of-distribution actions at all — this is IQL's alternative route to conservatism, with no explicit penalty term needed. `Q` is fit by ordinary TD regression against `V(s')`, and the actor is extracted afterward via **advantage-weighted regression (AWR)**. Like Cal-QL, the online phase reuses the identical offline loss — only the data source changes.

Because online fine-tuning for both backbones is literally the same update rule as offline pretraining, any plasticity lost offline carries forward directly into the online phase rather than being reset by an algorithm switch.

---

## Architecture

```
algorithms/
  networks.py   — shared Actor (squashed Gaussian policy), Critic (twin Q), VNetwork (IQL's V)
  buffer.py     — ReplayBuffer (fixed-size, stores Monte-Carlo return-to-go per transition) and
                  MixedBuffer (mixes a frozen offline buffer with a growing online buffer, for Phase 2)
  cal_ql.py     — Cal-QL agent: CQL penalty + calibration term, actor/critic/alpha updates
  iql.py        — IQL agent: expectile value regression + TD critic + AWR actor extraction

evaluation/
  diagnostics.py — per-layer activation statistics (FAU, dormant ratio, dead fraction,
                   linearized fraction), effective rank (SRank) of the penultimate layer,
                   and critic weight norm — all cheap, forward-pass-only measurements
  probes.py      — the two active plasticity probes (see below) — these actually retrain a
                   throwaway copy of the critic for a short budget, so they're the
                   expensive, ground-truth measurement that the cheap diagnostics are
                   checked against

scripts/
  collection.py  — Phase 0: builds the shared offline dataset
  pipeline.py    — orchestrates Phase 1 (offline pretraining sweep) and Phase 2 (online
                   branching sweep) for both backbones, calling into evaluation/ at every
                   checkpoint and persisting results + checkpoints to disk
  analysis.py    — turns the persisted results into the comparison plots and the
                   correlation analysis that actually answers the research question

configs/
  pendulum_cal_ql.yaml, pendulum_iql.yaml — per-backbone hyperparameters (network size,
  learning rates, step budgets, backbone-specific knobs like Cal-QL's num_cql_samples)

PLAN.md — the research design document; defines the experiment structure and the
          normative requirements (e.g. probe infrastructure must be held fixed across
          all branches for a given backbone/seed) that the implementation has to satisfy
```

### Why the plasticity measurement suite is split into two tiers

- **Cheap, forward-pass-only diagnostics** (`diagnostics.py`): run at every single eval checkpoint for free. These describe the *symptom* — how many critic units have gone dormant/dead, how linear the network has become, how much of its representational capacity (SRank) remains, how large its weights have grown.
- **Expensive, training-based probes** (`probes.py`): the actual test of whether the critic can still *learn*, not just whether it still *activates* normally.
  - **Probe 1 (random-target fitting)**: freeze a randomly-initialized target network, generate fixed targets from it, then compare how well a copy of the current critic fits those targets after a short training burst versus how well a freshly-initialized network of the same architecture fits them. A ratio near 1 means no plasticity loss; a ratio near 0 means the critic has lost the ability to fit new targets relative to a network that's never been trained on anything.
  - **Probe 2 (TD to another policy)**: same comparison, but the target is a real TD bootstrap through a frozen, randomly-initialized actor (drawn once per run, not per checkpoint, so the target task itself never changes) — this tests plasticity on an RL-shaped target rather than a purely supervised one.
  - Both probes run only on `Q1` (to control compute cost) and only on a copy of the critic — the agent's real critic is never touched by probing.

---

## Process

**Phase 0 — build the offline dataset** (`collection.py`): train a plain SAC agent online for a short, deliberately under-converged budget (a "mediocre" behavior policy, analogous to D4RL's "medium" datasets), then roll it out with extra action noise to fill a fixed-size buffer. Each transition also gets a discounted Monte-Carlo return-to-go computed and stored, since Cal-QL's calibration term needs it. This buffer is frozen to disk and shared by both backbones — it's the only thing Phase 1 ever sees.

**Phase 1 — offline pretraining sweep** (`pipeline.py`'s offline sweep): for each backbone and each of several random seeds, train an agent purely on the frozen offline buffer until its return saturates. Plasticity diagnostics and probes run at every eval checkpoint along the way — this is the raw data for research question (1).

**Phase 2 — online branching sweep** (`pipeline.py`'s online sweep): for every single checkpoint saved during Phase 1 (not just the final one), load that checkpoint and fine-tune an independent copy online for a fixed step budget — real environment interaction, with the frozen offline buffer still mixed into every training batch (`MixedBuffer`) so the agent doesn't forget the offline data. The exploration seed and the frozen probe actor/target network are held fixed across every branch for a given (backbone, seed) pair, so the *only* thing that differs between branches is which offline checkpoint they started from. Plasticity diagnostics run here too, at every eval point, alongside online return.

**Analysis** (`analysis.py`): pulls together the offline-phase plasticity curves, the online-phase improvement achieved from each branch point, and correlates the two — this is where research question (2) actually gets answered. It also produces the backbone-comparison plots that make up the secondary, descriptive half of the project.

### Why it's structured this way
The core design constraint driving all of this is that plasticity loss is hypothesized to accrue *during offline pretraining itself*, not only once online fine-tuning begins — so measurement can't be deferred to Phase 2, and the online sweep can't just branch from the final offline checkpoint. Branching from *every* offline checkpoint is what turns "amount of offline pretraining" into an independent variable that can be correlated against online outcomes, rather than a single anecdotal before/after comparison.

---

## Results & Interpretation (first full run, 3 seeds, both backbones, complete sweep)

> **Warning, added 2026-12-13.** The findings below are v1's **Pendulum** results, and a later re-check did not support all of them.
> - **Finding 1:** weight growth is real. The probes were already near their lowest at 250k and were driven mostly by feature size and probe design, so "plasticity is lost with longer offline training" is not established.
> - **Finding 2:** returns before and after branching used different start states, so the gains (`delta`) are not reliable.
> - **Finding 3:** offline and online diagnostics used different probe setups, so their changes cannot be compared.
> - Also: most IQL offline checkpoints lack optimizer state, and Cal-QL's calibration floor is not valid under Pendulum's episode cut-off.

Analysis was run against the first complete dataset (all 6 backbone×seed combinations, offline + online, no gaps). Plots live in `results/results/`: `offline_sweep.png`, `online_sweep.png`, `plasticity_analysis_cal_ql.png`, `plasticity_analysis_iql.png`. (Note: `analysis.py`'s `main()` is hardcoded to a single backbone with `branches_dir=None`, which silently skips the correlation rows — the per-backbone correlation figures were produced by calling its underlying functions directly, once per backbone, not by running `main()` as-is. `online_sweep.png` was also replaced — the original `plot_online_sweep()` output is uninformative here because each branch only has one eval point, since `eval_every == online_steps`; the replacement plots pre-branch vs. post-branch return and delta_return per checkpoint instead.)

### Finding 1: the critic does lose plasticity with longer offline training — well-supported

Three independent signals agree, in both backbones, across the full 250k→1M offline step range:
- **Weight norm climbs continuously and monotonically** (Cal-QL ~145→216, IQL ~155→270) — unbounded weight growth, a known plasticity-loss symptom.
- **Dead/dormant critic units increase steadily** (e.g. IQL's `q1_dormant_ratio` 0.19→0.33, `q1_dead_fraction` 0.10→0.20, both cleanly monotonic across all 4 checkpoints).
- **Both direct plasticity probes collapse early and stay collapsed** — probe1 and probe2 (which literally test "can this critic still learn a new target") drop toward near-zero by the 500k-step checkpoint in both backbones and never recover, meaning most of the loss in raw learnability happens early, not gradually across the whole run.

### Finding 2: this does *not* appear to cap online improvement — also fairly well-supported, with the key evidence being a convergence effect

Exact numbers (pre-branch return → post-branch return after 250k online steps, mean across 3 seeds):

| backbone | checkpoint | pre-branch return | post-branch return | delta |
|---|---|---|---|---|
| cal_ql | 250k | -277.3 | -175.3 | +102.0 |
| cal_ql | 500k | -280.0 | -173.8 | +106.1 |
| cal_ql | 750k | -299.6 | -172.4 | +127.2 |
| cal_ql | 1M | -356.0 | -184.1 | +172.0 |
| iql | 250k | -254.2 | -174.1 | +80.1 |
| iql | 500k | -236.8 | -174.8 | +61.9 |
| iql | 750k | -279.6 | -174.7 | +104.9 |
| iql | 1M | -261.2 | -173.7 | +87.5 |

**Post-branch return is nearly constant (range -172.4 to -184.1, ~12-point spread) across all 8 combinations, while pre-branch return spans -236.8 to -356.0 (~119-point spread) and gets worse with more offline training.** Even the single most plasticity-degraded checkpoint in the whole dataset (Cal-QL @ 1M — worst `q1_dead_fraction`, worst `q1_weight_norm`, worst pre-branch return) still climbed back to -184.1, within noise of every other checkpoint's result. If lost plasticity capped improvement capacity, the most degraded checkpoints should have fallen *short* of the others after online fine-tuning — instead they all converge to the same place. Visually, this is the gap between the tightly-clustered triangles (post) vs. widely-scattered circles (pre) in `online_sweep.png`'s left panel.

This also explains why the raw correlation numbers (pooled per-checkpoint plasticity metric vs. `delta_return`, printed by the analysis script) look backwards at first glance — e.g. `q1_dead_fraction` and `q1_weight_norm` both correlate *positively* with `delta_return` in both backbones. Since post-branch return is ~constant, `delta_return = post − pre` is driven almost mechanically by how bad `pre` was, which is itself just "how degraded was the starting point" — not a real measurement of improvement *capacity*. The correlation table is confounded by this and shouldn't be read as evidence either for or against the capping hypothesis on its own.

### Open limitation: this experiment cannot speak to the actor at all
Every diagnostic and both probes (`evaluation/diagnostics.py`, `evaluation/probes.py`) operate exclusively on `agent.critic.q1`/`q2` — confirmed directly in `collect_plasticity_metrics` (`scripts/pipeline.py`). The actor (`agent.actor`) is never measured; it only appears as a frozen external bootstrap target for probe 2. So no claim about whether critic plasticity loss "drives" actor plasticity loss is supported by this data — there's no actor-side plasticity measurement to compare against. What *is* true structurally (not empirically): both backbones' actor loss is mathematically computed from the critic's own Q-estimates (Cal-QL maximizes `critic.min(s, new_action)` directly; IQL's AWR weights come from `target_q - V(s)`), so the actor's training signal is architecturally downstream of the critic — but that's a fact about how the algorithms are wired, not a result this experiment measured.

### Honest caveat on sample size
All of the above is based on only 3 seeds × 4 checkpoints per backbone (n=12 pooled points per backbone for the correlation table). The convergence finding (Finding 2) is a clean, low-ambiguity pattern that doesn't depend on that small n as heavily — it's a direct comparison of absolute numbers, not a correlation. The correlation-based evidence is weaker and more sensitive to sample size.

### Finding 3: how diagnostics/probes change *during* online fine-tuning itself, and the one metric that actually tracks improvement

Compared each metric's value at the end of offline training (pre-branch) against its value at the end of that branch's 250k online steps (post-branch), per checkpoint/seed:

- **Gets worse after online training, in every single case, both backbones:** `probe2_ratio` (drops further toward zero — e.g. IQL 0.0062→0.0006 at the 250k checkpoint), `q1_fau` (fewer active units), `q1_dormant_ratio` (more dormant units), `q1_weight_norm` (keeps growing — IQL grows notably more during the online phase than Cal-QL does).
- **Gets better after online training, in every single case, both backbones:** `q1_srank` (representational rank goes up, likely because online rollout data diversifies what the surviving active units respond to), `q1_linearized_fraction` (fewer over-saturated "always-on" units).
- **No clear direction:** `probe1_ratio`, `q1_dead_fraction`.

Then checked which of these *changes* actually tracks `delta_return`, at the seed level (n=12 per backbone, not just 4 checkpoint-means): **`probe2_ratio`'s change is the standout** — pearson +0.673 / spearman +0.678 for Cal-QL, pearson +0.485 / spearman +0.476 for IQL. Every other metric is weak and inconsistent in sign between the two backbones (e.g. `q1_fau`'s change correlates +0.46 for Cal-QL but -0.31 for IQL; `q1_dead_fraction` +0.29 for IQL but -0.35 for Cal-QL). `q1_srank` and `q1_weight_norm` — despite being the two diagnostics with the cleanest, most consistent *trends* — show essentially zero correlation with delta_return in either backbone.

**Reading it:** since `probe2_ratio`'s change is always negative (plasticity keeps eroding online, per above), the positive correlation means branches where probe2 eroded *less* during online fine-tuning tended to improve *more*, and branches where it eroded *more* tended to improve *less* — consistent in direction across both algorithms. This is a meaningfully different, less-confounded finding than the static-level correlations in Finding 2's correlation table: it isn't just restating "longer offline training → worse everything," because `probe2_ratio`'s change doesn't move monotonically with checkpoint step in either backbone — it carries real seed-to-seed signal. Of everything measured, this is the closest this dataset comes to a genuine, reproducible (if modest, r≈0.5–0.7) link between an actual plasticity probe and online improvement.

**The cheap diagnostics (activation stats, SRank, weight norm) do not show a reliable pattern with return, at either the static level or in how much they change online** — only the probe does. It's also worth noting that none of the diagnostics track the *shape* of the offline return curve (which rises from 250k to 500k, then falls from 500k to 1M) — nearly every diagnostic moves monotonically across all four checkpoints in one direction, so by construction none of them can trace a rise-then-fall shape the way return does; at best a monotonically-worsening diagnostic happens to overlap with return's decline on the 500k→1M half, which isn't the same as actually tracking it. With only 4 checkpoints, properly testing whether any diagnostic's rate of change matches return's rate of change isn't really possible with this dataset — it would need a finer step resolution to say anything reliable.

### v1 on LunarLander (means of 3 seeds)

| Backbone | Offline steps | Weight norm | Dead units | SRank | Return before online | Return after 250k online |
|---|---|---|---|---|---|---|
| Cal-QL | 250k | 149 | 0.076 | 133 | −194 | −74 |
| Cal-QL | 500k | 180 | 0.076 | 135 | −173 | −95 |
| Cal-QL | 750k | 199 | 0.074 | 137 | −326 | −90 |
| Cal-QL | 1M | 215 | 0.075 | 137 | −466 | −76 |
| IQL | 250k | 76 | 0.090 | 173 | −71 | 223 |
| IQL | 500k | 95 | 0.090 | 176 | −93 | 199 |
| IQL | 750k | 112 | 0.094 | 178 | −187 | 171 |
| IQL | 1M | 124 | 0.099 | 179 | −168 | 163 |

Weight norm grows and the return before online training gets worse. Dead units and SRank barely move. After online training, Cal-QL ends at about the same level whatever the offline length; IQL ends lower the longer it trained offline.

---

## v2: results and conclusions

v2 is a new experiment, separate from v1. It trains a plain critic (TD on the data's own next actions, no actor) and asks whether cheap diagnostics are related to, or responsible for, plasticity loss. Both environments were run in full: training, tests and pushes.

Results are in `Critic-Performance-Experiment-v2/Critic-Experiment-Pendulum-v2.0/results/v2_pendulum/` and `.../Critic-Experiment-LunarLander-v2.0/results/v2_lunarlander/`. The plan copy further down has older "not yet run" status lines; this section replaces them.

Score = share of a random offset the critic failed to learn (lower is better).

| | Pendulum | LunarLander |
|---|---|---|
| New critics (median / worst) | 0.030 / 0.035 | 0.023 / 0.028 |
| Trained critics at 10k updates | 0.11–0.12 | 0.077–0.093 |
| Trained critics at 100k updates | 0.066–0.076 | 0.054–0.071 |
| Lost plasticity | all 9 | all 9 |

- **The loss is early.** It is worst at 10k updates, the first saved checkpoint, then partly recovers.
- **Pushes, adding:** switching units off (A), linearizing units (B), growing weights (D) and lowering SRank (E) each made new critics lose plasticity. Uneven layers (C) did not. For D and E the control also did, so they do not isolate weight norm or SRank.
- **Pushes, removing (Pendulum, plain score 0.072):** shrinking weights and outputs (remove D) helped most (0.051; its control 0.063). Removing dead or linearized units did not clearly help, and restoring even layers made it worse (0.093).
- **Pushes, removing (LunarLander, plain score 0.064):** remove D 0.014 and its control 0.011. The control gives the same smaller outputs by changing only the last layer, so **output size, not the weights of the earlier layers, is what matters**. Remove A and B did not count as carried out. Remove C barely helped (0.058).

**Do not take the conclusion tables in `summary.md` at face value.** They were written for a loss that grows steadily; this loss is early. LunarLander's "dead units: likely a cause" does not hold: trained critics do not have more dead, dormant or linearized units or lower SRank than new ones.

---

## v2 Experiment Plan

A copy of `Critic-Performance-Experiment-v2/PLAN.md` as of 2026-12-13. File paths in it are relative to that folder's experiment folders. See "v2: results and conclusions" above for what happened.

Written 2026-12-07; merged into one standardized plan for both environments 2026-12-12.

**Status — Pendulum:** stage 0's checks all passed (reports in
`Critic-Experiment-Pendulum-v2.0/results/stage0/`); `check.py` was then removed, as its job was done.
On 2026-12-09 the design was narrowed: plain critics only, 3 seeds, 10 new critics. No later
stage has been run.
**Status — LunarLander:** written 2026-12-12. Not yet run.

This plan covers both environments. Section 4 lists what's shared and what differs.

### 1. Question

Are any of the cheap diagnostics **related to**, or **responsible for**, a critic losing its ability to learn (its plasticity)?

### 2. Background

- In a check with the kind of test used here (one random offset, best of five learning rates), v1's Pendulum critics after 1M updates scored 0.11–0.14 and new critics 0.03–0.05. Lower is better. So something is lost.
- v1 cannot say why, because it never changed one property at a time.
- v2 trains plain critics (3 seeds), **watches** which diagnostics follow the loss, then **pushes** one property at a time by hand.

v2 is small: a critic only. No actor, no online phase, no returns.

### 3. Terms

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

### 4. Setup

#### Environments and data

Both environments reuse a v1 offline buffer, read-only; v2 does not rebuild it.

| | Pendulum-v1 | LunarLanderContinuous-v3 |
|---|---|---|
| Source buffer | v1's buffer (20,000 transitions), `../../Critic-Performance-Experiment-v1/Critic-Experiment-Pendulum-v1.0/results/results/pendulum_offline_buffer.npz` | v1's buffer (20,000 transitions, identical across all six of v1's LunarLander runs - built from a dataset seed fixed independently of training seed), copied locally into `Critic-Experiment-LunarLander-v2.0/data/lunarlander_offline_buffer.npz` |
| Usable transitions | 19,900 (confirmed, stage 0) | not yet computed - run not yet done |
| How seeds run | one after another | one per notebook, in parallel, then one combine run |
| Probes (learning test, section 6) | run afterwards by hand | run at the end of the combine run |

A transition is **usable** if the episode truly ended there, or the next row belongs to the same episode (`next_obs[i] == obs[i+1]`), so the next action is known.

#### Critic and training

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

### 5. Training runs

Every run is plain training as set out in section 4; only the seed differs. There are 3 runs per environment: seeds 0, 1 and 2.

- **Pendulum**: trained one after the other, in one process: `python run.py`.
- **LunarLander**: trained one seed per notebook, in parallel, then combined:

```
python run.py --seed 0     # seeds 1 and 2 in other notebooks, at the same time
python run.py --combine --from <the three outputs>
```

A LunarLander seed run trains to 100,000 updates and tests its three checkpoints. The combine run tests the 10 new critics, runs the watch test, builds and tests the pushed critics, and runs the two probes. If no critic has lost plasticity, the combine run says to train each seed on to 250,000. Run the combine on the same kind of machine as the seeds: scores differ a little between machines.

**Divergence.** If the average |Q| on the data goes above (largest reward size in use) / 0.01, stop the run, report it, and leave it out of the conclusions.

### 6. The learning test

#### The random offset

For each transition (state `s`, action `a`):

```
offset(s, a) = sin(100000 * offset_network(s, a))
```

- The **offset network** has the same shape as the critic: state and action in, two layers of 256 with ReLU, one number out. Its weights are random and it is never trained; its only job is to produce the offsets. Random offset A comes from an offset network built with seed 901, random offset B from one built with seed 902.
- `sin` keeps the result between -1 and 1.
- Because of the factor 100,000, the offset goes up and down once when the input changes by about 0.001. Test points are typically 0.2–0.3 apart, so one point's offset says nothing about its neighbour's (measured correlation about 0). To the critic they look like random numbers.
- It is not noise that changes between steps: the same (s, a) always has the same value, and every critic gets the same values.

Example from Pendulum: on one transition v1's Cal-QL critic (seed 0, 1M updates) outputs -285.911 and random offset A is +0.825, so the target is -285.086.

#### The test, for one saved critic

1. Take usable transitions (random seed 0), the same for every critic in that environment: **256 for Pendulum; 1,024 for LunarLander, in batches of 256** (with only 256 points, new LunarLander critics score 0.000 - no signal).
2. Target = the critic's own output on them **plus** the random offset. The critic keeps what it already says; the offset is the new thing to learn.
3. Train a copy: fresh Adam, 10,000 steps of 256 transitions each. That is all of them every step (Pendulum); for LunarLander, cycle through the 1,024 points in batches of 256.
4. Score = mean squared error to the target over all the points, divided by the variance of the offsets. About 1 means nothing was learned and 0 means it was learned exactly. Take the median over steps 9,000–10,000 (recorded every 25 steps). The median over steps 400–500 is saved as the early score.
5. Do this at learning rates **1e-3, 3e-4 and 3e-5** with random offset A. Then run random offset B at the best of the three.
6. **The critic's score is the average of A and B at that rate.**

Test 10 new critics (seeds 0–9) the same way, per environment.

### 7. Diagnostics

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

### 8. Watch test

Using the plain critics at 10,000, 50,000 and the final length: 3 seeds × 3 checkpoints = 9 critics per environment.

1. For each diagnostic, take the rank (Spearman) correlation between its value and the score over the 9 critics.
2. A diagnostic **passes** if the correlation is at least 0.5 in the expected direction, and has that same sign inside each seed (3 checkpoints each).

Checkpoints from one run are not independent, and many diagnostics change just because training goes on, so 9 critics from 3 runs make a weak basis. Read a pass as a warning sign that the push tests then check.

**Plots.** `analyze.py` also draws one picture per environment (`results/plots/watch_pendulum.png`, `results/plots/watch_lunarlander.png`): the score and each diagnostic at the 3 checkpoints, one line per seed, with the range of the 10 new critics as a grey band (and the loss line on the score panel). The pass or fail above is decided by the correlation rule, not by looking at the picture; the picture is for reading the pattern directly.

### 9. Push tests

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

#### Details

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

#### Is each push strong enough? (Pendulum calibration)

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

### 10. Conclusions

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

### 11. Stages

| Stage | Environment | Work | Runs | Time |
|---|---|---|---|---|
| 0 | Pendulum | write code, make data, run checks | – | done |
| 1 | Pendulum | plain seeds 0, 1 and 2, tested at all 3 checkpoints; 10 new critics | 3 | about 1.3 h |
| 2 | Pendulum | pushes (42 critics) | – | 1–2 h |
| 1 | LunarLander | 3 seeds in parallel notebooks (100k updates each) + 1 combine run (tests new critics, watch test, pushes, probes) | 4 (3 seed notebooks + 1 combine) | not yet run |
| 2 | LunarLander | pushes (42 critics), via the combine run | – | not yet run |

Pendulum estimates are for one process at a time on this machine. Stage 0 measured about 4–6 ms per update and 2–3 minutes to test one critic. LunarLander estimates are not yet available (not yet run).

#### Stage 0 checks (all passed on 2026-12-07, Pendulum)

| Check | Result |
|---|---|
| Pendulum data gives 19,900 usable transitions | 19,900 |
| The test gives values close to the earlier check: 0.11–0.14 for v1's 1M Pendulum critics, 0.03–0.05 for new ones (random offset A at the best rate). Accepted ranges, set before the run: 0.08–0.17 and 0.02–0.07 | 0.086–0.111 and 0.029–0.032. The 1M critics came out lower than in the earlier check; why was not looked into |
| Push C leaves outputs unchanged; pushes A and B and recycling change their diagnostic as intended | yes, with v1's 1M Pendulum critics standing in for critics that lost plasticity |
| The same seed run twice gives the same network | yes, also after stopping and resuming |

A later check (2026-12-09, script not kept in the project) ran the real training code with shortened settings and confirmed that a run that blows up stops and is marked as diverged, and that a normal run is not stopped.

A check of pushes D and E (2026-12-09, script not kept in the project), using v1's three 1M Pendulum IQL critics in place of worst learners: 42 pushed critics are made; D and its control compute the same function (largest relative difference 1.8e-06); E and its control leave the outputs unchanged (3.6e-07) and the control leaves SRank alone; every push moved its diagnostic at least half as far as intended; and the analysis rules give the right pass/fail on made-up results.

LunarLander has not yet had an equivalent stage 0 check.

#### Decision rules (fixed in advance, both environments)

- After stage 1, if none of the 3 plain critics has lost plasticity at 100,000: continue all three to 250,000 and test again. If one then has, use 250,000 as the final length from there on, with checkpoints at 10,000, 50,000 and 250,000 (training takes about 2.5 times longer). If still not, stop and report that.
- A run that diverged is left out of the conclusions.
- No seeds are added.
- If no critic has lost plasticity at the final length, there are no worst learners and stage 2 is not run: nothing exists to match the pushes to.

### 12. Files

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

### 13. Not covered, and limits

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

#### Ideas for later (not in the code)

Ways to train a critic that might make it lose plasticity, to try if plain training does not:

- **Moving targets:** replace the reward with a new made-up reward every 5,000 updates, so the critic keeps chasing new answers (Lyle et al. 2023; Sokar et al. 2023).
- **Priming:** train on only 100 transitions for the first 50,000 updates, then on all of them (Nikishin et al. 2022).

### 14. Where the design comes from

Links are in `Project Context/Critic Plasticity Research/Context.md`, under Resources.

| Part | Source |
|---|---|
| Learning test | Lyle et al. 2024, building on Lyle et al. 2023 |
| Recycling units | Sokar et al. 2023 (ReDo); the size scaling is added here |
| Linearized units, uneven layers | Lyle et al. 2024 |
| SRank (definition) | Kumar et al. 2021 |
| Weight norm pushes | Lyle et al. 2024 (rescaling the weights; effective learning rate); the edits D and E are chosen here |
| Chosen here | critic-only training, the three learning rates (from the v1 Pendulum check), the rule for lost plasticity, the watch and push rules, push strengths, pushes D and E |

---

## v3: results and conclusions

v3 asks whether **scale** (size of the weights, hidden features and predictions) causes, or is related to, plasticity loss, and where in the critic the loss sits.

### Where it stands (2026-12-16): finished

- A first, larger version was run on both environments on 2026-12-13. It was then cut to the parts about scale and the output layer, and one test was added: large output weights against large old predictions.
- The cut-down version was run in full on both environments on 2026-12-16 (Kaggle, 98 tested critics each). **The results below are from that run.** The experiments stop here.
- Results: `Critic-Performance-Experiment-v3/Critic-Experiment-Pendulum-v3.0/results/v3_pendulum/` and `.../Critic-Experiment-LunarLander-v3.0/results/v3_lunarlander/`.
- The first version's result folders and saved critics have been deleted. Its code, summaries, scores and plots are in git commit `cde945b`.
- The current code is not committed.

### Main results

1. **The loss is real in both environments.** Plain trained critics end up about 10 times worse than new ones. On Pendulum it appears early and partly recovers; on LunarLander it keeps growing.
2. **It sits mainly in the output layer.** A new output layer removes 86% (10k) and 71% (50k) of it on Pendulum, and 89% and 95% on LunarLander. This is the firmest result.
3. **Large hidden features do not cause it; large output weights alone do very little.**
4. **Output weights or old predictions is unresolved.** LunarLander leans towards old predictions; on Pendulum neither copy brought learning back.
5. **Holding scale down is unresolved.** Some help on LunarLander, none shown on Pendulum.
6. **Scale does not rise and fall with the loss** by the plan's rule. Output size has a small positive link in the mixed model in both environments.

### Tests run

| Kind | Test | Name in code | What it does |
|---|---|---|---|
| Training | plain | `plain` | trains normally; produces the loss |
| Training | scale held down | `scale_held` | rewards × 0.01 and hidden weights kept at their starting size |
| Run on every critic | learn something new, keeping old predictions | `add_and_keep` | **the score** |
| Run on every critic | the same with a full-sized pattern | `keep_full_size_final` | side score for `scale_held` |
| Run on every critic | learn a new pattern, replacing the old | `replace_pattern` | tries to separate "can't learn" from "burdened by memory" |
| Changed trained critic | new output layer | `new_output_layer` | output weights and predictions both small |
| Changed trained critic | small weights | `small_weights` | only the output weights shrunk; predictions unchanged |
| Changed trained critic | large weights | `large_weights` | weights kept at trained size; predictions almost zero |
| Changed new critic | large hidden features | `big_features` | do large features alone cause the loss? |
| Changed new critic | large predictions | `big_predictions` | do large predictions alone cause it? |
| Changed new critic | large output weights | `big_output_weights` | do large output weights alone cause it? |
| Comparison | new critics | `new` | the baseline that defines "lost" |
| Analysis | scale tracking | tracking | do feature and prediction size rise and fall with the loss? |

**Dropped before this run:** everything about rank collapse (InFeR training, the combined training, the rank-lowering edit, SRank and its verdicts), the smooth-pattern and TD re-learning tasks, the NTK, update size (effective learning rate), which-came-first timing, and dead and inactive unit counts. Rank collapse did not appear to be needed in the first version (LunarLander critics lost plasticity without losing rank). It was not shown to be harmless.

### Scores

Score = final error on the main task, mean of 3 seeds (lower is better).

| | Pendulum | LunarLander |
|---|---|---|
| New critics, full-size pattern (median / worst) | 0.011 / 0.019 | 0.006 / 0.008 |
| New critics, pattern × 0.01 (median / worst) | 0.152 / 0.176 | 0.034 / 0.050 |

| Updates | Pendulum plain | Pendulum scale held | LunarLander plain | LunarLander scale held |
|---|---|---|---|---|
| 500 | 0.131 | 0.144 | 0.007 | 0.033 |
| 1,000 | 0.176 | 0.146 | 0.009 | 0.032 |
| 2,000 | 0.216 | 0.140 | 0.013 | 0.039 |
| 5,000 | 0.149 | 0.088 | 0.030 | 0.045 |
| 10,000 | 0.159 | 0.118 | 0.047 | 0.041 |
| 25,000 | 0.125 | 0.122 | 0.066 | 0.036 |
| 50,000 | 0.114 | 0.123 | 0.069 | 0.027 |

Scale held is on the pattern × 0.01, so compare it with the second row of new critics. On the full-size pattern (at the learning rate picked for the small one) it scores 0.53 / 0.54 on Pendulum and 0.013 / 0.042 on LunarLander at 10k / 50k.

### Changed copies of plain trained critics

Score, and share of the loss removed (mean of 3).

| Copy | Pendulum 10k | Pendulum 50k | LunarLander 10k | LunarLander 50k |
|---|---|---|---|---|
| trained, unchanged | 0.159 | 0.114 | 0.047 | 0.069 |
| new output layer | 0.032 (86%) | 0.041 (71%) | 0.010 (89%) | 0.009 (95%) |
| small weights | 0.190 (−21%) | 0.150 (−35%) | 0.043 (9%) | 0.067 (4%) |
| large weights | 0.207 (−32%) | 0.287 (−167%) | 0.017 (73%) | 0.035 (54%) |

Shares are computed from the mean scores, so they differ by a few points from `summary.md`, which averages the per-seed shares.

- **Small weights does not test weight size (design error).** With Adam, dividing the output layer by k and multiplying the output by a fixed k is the same as giving that layer a learning rate k times larger. It shows only that bigger output-layer steps do not help.
- **Large weights** removes at least half the loss on LunarLander (per seed at 50k: 73%, 38%, 48%) and makes it worse on Pendulum. The weights are hand-made.

### Changed new critics

Mean of 3; unedited is 0.014 on Pendulum, 0.003 on LunarLander. "Passes" = the plan's bar for being enough to cause the loss.

| Change | Pendulum | LunarLander |
|---|---|---|
| Large hidden features | 0.013, passes 0 of 3 | 0.006, passes 0 of 3 |
| Large output weights | 0.020, passes 0 of 3 | 0.010, passes 0 of 3 |
| Large predictions | 0.108, passes 1 of 3 | 0.207, passes 3 of 3 |

### What not to quote from the saved `summary.md`

- **"Both have to be removed" (Pendulum) and "the burden of keeping large predictions" (LunarLander):** both readings lean on small weights failing, which is uninformative.
- **"Large predictions are enough" (LunarLander):** that edit needs an output weight size of 270–530, while no trained critic goes above about 8 (LunarLander) or 15 (Pendulum). It does best at the lowest learning rates tried.
- **"Holding scale prevents the loss" / "scale is necessary":** scale held down is compared with new critics on the shrunken pattern, which they also struggle with.
- **"Closes 391% of the gap"** (scale held, new output layer): the gap is too small for a share to mean anything.
- **Learn-a-new-pattern "general loss of ability" or "mixed":** each error is divided by its starting error, which is far larger for trained critics. In absolute terms trained critics are worse than new ones but still learn 90% or more of the new pattern.

### Compared with the first version

- LunarLander's scores for plain, scale held, new output layer and the three edits are essentially identical.
- Pendulum moved a little. Large predictions passed 3 of 3 before and 1 of 3 now. Scale held no longer looks better than plain at 50k (0.123 against 0.114; before 0.094 against 0.112). Single Pendulum scores moved by up to about 0.04 between runs, so differences of a few hundredths are not meaningful.

### Known limits

- **Five learning rates are too few.** New critics do best at the highest rate tried, and scale-held critics on Pendulum at the lowest. A check with extra rates on the first version showed the early loss is smaller or later than reported; the loss at 10k and 50k stood.
- **Scale held down is judged on the shrunken pattern.** Judging it on the full-size pattern was considered and left out.
- **Large predictions** needs unrealistic output weights, and **learn a new pattern** is unfair to trained critics, which start much further from the target.
- One critic type, 3 seeds, one dataset per environment.

### If this is picked up again

- Redesign the weights test so it does not reduce to a learning-rate change, for example by shrinking trained output weights together with their predictions in graded steps.
- Add learning rates 1e-5 and 1e-2.
- Judge scale held down on the full-size pattern with its own learning rate.

---

## v3 Experiment Plan

A copy of `Critic-Performance-Experiment-v3/PLAN.md` as of 2026-12-16. File paths in it are relative to that folder's experiment folders.

Written 2026-12-12, cut down and renamed 2026-12-16. Folders: `Critic-Experiment-Pendulum-v3.0/` and `Critic-Experiment-LunarLander-v3.0/` (identical code; `config.yaml` differs).

**Status:** the code follows this plan, and it was run in full on both environments on 2026-12-16. Results and their caveats are in the section above. The names in section 13 are those of the first version's results, which now exist only in git commit `cde945b`.

### 1. Question

In a critic trained offline by TD learning, is **scale** a cause of its loss of plasticity, or related to it? Scale means the size of the weights, the hidden features and the output (Q values).

| Evidence | Asks | How |
|---|---|---|
| Training | If scale is held down while the critic trains, does the loss go away? | two training setups (section 7) |
| Edits | If a new critic is given large scale, does it lose plasticity? | three edits (section 8) |
| Tracking | Does scale rise and fall with the loss, beyond training time? | analysis of all tested critics (section 9) |

Where the loss sits is located by giving trained critics a new output layer (section 7).

Out of scope: rank collapse, fixes, actors, online training, Cal-QL and IQL. Rank was **not** shown to be harmless; it was never tested cleanly.

### 2. Terms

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

### 3. Data and critic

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

### 4. Training setups

| Setup | ρ | Hidden weights held | What it is for |
|---|---|---|---|
| `plain` | 1 | no | produces the loss of plasticity that everything else studies |
| `scale_held` | 0.01 | yes | stops scale growing while the critic trains |

`scale_held` closes two routes by which scale grows:
1. **Output scale:** ρ = 0.01 keeps Q small.
2. **Hidden scale:** after every optimizer step, the joint vector [W, b] of each hidden layer is rescaled to its starting norm. The output layer is left free so the critic can still fit its values.

### 5. The plasticity test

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

### 6. Measurements

On every tested critic, before the test, on the test points:

| Group | Measure |
|---|---|
| Scale | weight norm ([W, b]) of each layer and in total; mean ‖h₁‖ and mean ‖h₂‖; mean Q, std Q, mean \|Q\| |

### 7. Training and the new output layer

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

`small_weights` works because each update step then moves the output k times further in proportion. **After the run:** this is the same as raising the output layer's learning rate k times, so it does not test weight size. `large_weights` is a hand-made weight pattern that training would not produce, so read its result with that in mind.

### 8. Edits

New critics 10, 11, 12 (used nowhere else), each tested unedited and with each edit (12 critics). One level per edit: `plain`'s seed mean at the worst checkpoint.

| Edit | How | Predictions |
|---|---|---|
| `big_features` | layer 1 [W, b] × a; layer 2 W × b_s, bias × a·b_s; output W × 1/(a·b_s), so mean ‖h₁‖ and ‖h₂‖ match the level | unchanged |
| `big_predictions` | output layer [W, b] × k, so std Q matches the level | multiplied by k |
| `big_output_weights` | layer 2 [W, b] × 1/c; output W × c, so the output weight norm matches the level | unchanged |

**Checks:** the targeted measure within ±10% of the level; the other scale measures within ±25% of the unedited critic (except those an edit changes by design); `big_features` and `big_output_weights` leave outputs unchanged (< 1e-5). Otherwise "not carried out".

**Sufficient** if, in all 3 critics, the edited critic has lost plasticity and its gap is at least 50% of `plain`'s.

### 9. Tracking

1. **Along each run:** Spearman correlation of the score with log ‖h₂‖ and log |Q|, over 8 points (new critic + 7 checkpoints), averaged over seeds.
2. **Mixed model** (seed as random intercept): `score ~ log_feat2 + log_absQ + log1p(step) + setup + new_output_layer`, predictors standardized.
3. **Edits on the same line:** predict the edited critics from the model fitted without them.

**Related** if the correlation has the expected sign (scale +) with |value| ≥ 0.5 in **both** setups, **and** the mixed-model coefficient has the expected sign with an interval excluding 0.

### 10. Conclusions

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

### 11. How to run

| Order | Command | Does |
|---|---|---|
| 1 | `python run.py --seed N` (N = 0, 1, 2; at the same time) | trains both setups for that seed, then tests its 14 checkpoints and 8 changed copies |
| 1 | `python run.py --baseline` (at the same time) | tests new critics 0–9 at both ρ, and 10–12 unedited |
| 2 | `python run.py --combine --from <all outputs>` | builds, checks and tests the edits; runs the analysis; writes the results |

Each command skips finished work. Run all testing on the same machine type: scores differ slightly between machines. Size per environment: 6 training runs and 98 tested critics.

### 12. Outputs

```
results/
  tests/<id>.json      one per tested critic
  train_logs/<setup>_seed<N>.csv
  tests.csv, summary.md
  plots/  trajectories, training, edits, tracking, new_output_layer, replace_pattern
```

IDs: `<setup>_seed<N>_<updates>`, `..._new_output_layer`, `..._small_weights`, `..._large_weights`, `new_seed<N>_rho<1|0.01>`, `new_seed<N>_unedited`, `edit_<name>_seed<N>`.

### 13. Names used by the earlier run

| Now | In the saved results |
|---|---|
| `plain`, `scale_held` | A1, A2 |
| `add_and_keep`, `replace_pattern` | T2, T4 |
| new output layer | `headreset` |
| `big_features`, `big_predictions`, `big_output_weights` | B1, B2, B4 |

The new code does not read the earlier result files or checkpoint names.

### 14. Limits and changes still to design (not built)

- **Learning rates are too few.** Add 1e-5 and 1e-2.
- **`big_predictions` needs output weights far larger than any trained critic has**, so it is not a fair test. Shrinking trained critics would be.
- **`scale_held` is compared with new critics at ρ = 0.01, which also score badly.** Judge it on the full-size task with its own learning rate.
- **`replace_pattern` is not fair to trained critics**, which start much further from the target. Fix this or drop it.
- **Tracking has no weight-norm predictor**, and its mixed model did not fit on LunarLander.
- **With two setups, "related" now needs both**, and `scale_held` barely varies in scale by design. This rule may be too strict.
- One critic type, 3 seeds, one dataset per environment.

---

## Resources

Papers collected while planning the v2 experiment (2026-12-07).

- [Understanding Plasticity in Neural Networks](https://arxiv.org/abs/2303.01486) — Lyle et al., 2023. Tests plasticity with new-target probes and asks which network properties explain its loss.
- [Disentangling the Causes of Plasticity Loss in Neural Networks](https://arxiv.org/abs/2402.18762) — Lyle et al., 2024 (preprint). Separates several mechanisms, including dead and linearized units, weight growth and large target averages.
- [Normalization and effective learning rates in reinforcement learning](https://arxiv.org/abs/2407.01800) — Lyle et al., 2024 (preprint). How weight growth changes the effective learning rate.
- [Plasticity Loss in Deep Reinforcement Learning: A Survey](https://arxiv.org/abs/2411.04832) — Klein et al., 2024. Overview of definitions, causes, measures and mitigations.
- [The Dormant Neuron Phenomenon in Deep Reinforcement Learning](https://arxiv.org/abs/2302.12902) — Sokar et al., 2023. Dormant units and recycling them (ReDo).
- [The Primacy Bias in Deep Reinforcement Learning](https://arxiv.org/abs/2205.07802) — Nikishin et al., 2022. Over-reliance on early experience, and periodic resets.
- [Implicit Under-Parameterization Inhibits Data-Efficient Deep Reinforcement Learning](https://arxiv.org/abs/2010.14498) — Kumar et al., 2021. Defines SRank (effective rank of the last hidden layer's features) and links its fall to poor performance; proposes a penalty that raises it.
- [An empirical study of implicit regularization in deep offline RL](https://arxiv.org/abs/2207.02099) — Gulcehre et al., 2022. Whether effective rank is linked to performance in offline RL.
- [Policy Plasticity Matters in Offline-to-Online Reinforcement Learning](https://arxiv.org/abs/2609.33127) — Huang et al., 2026 (preprint, "REFIT"). Actor plasticity across offline training budgets, and online improvement.
- [Rethinking Plasticity in Deep Reinforcement Learning](https://arxiv.org/abs/2603.21173) — He, 2026 (preprint, marked "an incomplete version"). Argues that plasticity loss is task-specific.
