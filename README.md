# Critic plasticity research

Does a critic trained offline lose its plasticity with longer offline pretraining, why, and does that limit later online improvement?

There are three experiments, each on two environments (Pendulum and LunarLander):

| Experiment | Folder | What it does | Question |
|---|---|---|---|
| **Offline-to-Online Baselines** | `Critic-Performance-Experiment-v1` | Cal-QL and IQL, long offline training, then online fine-tuning from every checkpoint | Do diagnostics and probes show plasticity loss, and does it limit online improvement? |
| **Diagnostic Interventions** | `Critic-Performance-Experiment-v2` | A plain TD critic. Watch cheap diagnostics, then change one property at a time | Do the cheap diagnostics (dead units, SRank, weight norm, ...) cause the loss? |
| **Scale and Output-Layer Analysis** | `Critic-Performance-Experiment-v3` | A plain TD critic. Hold scale down, edit new critics, change the output layer of trained ones | Does scale cause the loss, and where in the critic does it sit? |


## Setup

```
pip install -r requirements.txt
```

Run every command below from inside the environment folder it belongs to. Training and testing were run on Kaggle (CPU).
The commands were checked using Python 3.13.7. The saved results were produced on Kaggle, whose package versions were not recorded. 
Retraining does not give exactly the saved numbers: scores differ slightly between machines and, on Pendulum, between runs (by up to about 0.04). Re-running only the analysis on the saved tests gives the saved numbers exactly (see the last section).

### Offline data each experiment needs

- **Offline-to-Online Baselines:** none. It collects its own offline data for each environment and saves it as `pendulum_offline_buffer.npz` and `lunarlander_offline_buffer.npz` (NumPy `.npz` files).
- **Diagnostic Interventions:** `pendulum_offline_buffer.npz` and `lunarlander_offline_buffer.npz` from Offline-to-Online Baselines.
- **Scale and Output-Layer Analysis:** `pendulum_offline_buffer.npz` and `lunarlander_offline_buffer.npz` from Offline-to-Online Baselines.

## Results

1. **Offline-trained critics learn new things worse than new critics**, in both environments, in Diagnostic Interventions and Scale and Output-Layer Analysis. The loss starts early.
2. **It sits mainly in the output layer** and the size of its predictions. A new output layer removes 71% to 95% of it in Scale and Output-Layer Analysis. Shrinking outputs removes all of it on LunarLander and about half on Pendulum in Diagnostic Interventions.
3. **Dead units and rank collapse do not appear to explain it.** Removing dead or linearized units did not clearly help (Diagnostic Interventions).
4. **What inside the output layer causes it is not settled.** Large output weights, or the burden of keeping large old predictions, could not be separated (Scale and Output-Layer Analysis).
5. **Lost plasticity has not been shown to limit online improvement.** Only Offline-to-Online Baselines looked at this, and its plasticity measures were weak.

Where the saved results are (paths are inside each environment folder, for example `Critic-Performance-Experiment-v3/Critic-Experiment-Pendulum-v3.0/`):

| | Pendulum | LunarLander |
|---|---|---|
| Offline-to-Online Baselines | `results/results/` | `results/` (the merged runs are in `results/merged/`) |
| Diagnostic Interventions | `results/v2_pendulum/` | `results/v2_lunarlander/` |
| Scale and Output-Layer Analysis | `results/v3_pendulum/` | `results/v3_lunarlander/` |

Inside a result folder of the experiment 2 and 3: `checkpoints/` (saved critics), and `results/` with `tests/` (one JSON per tested critic), `tests.csv`, `results.json` (the analysis results), `train_logs/` and `plots/`.

---

## Offline-to-Online Baselines (v1)

Weight norm grows with offline training. More offline training did not lower the online returns in 3 of 4 settings. LunarLander IQL is the exception. 

**Pendulum** (mean of 3 seeds, return before and after 250k online steps):

| Backbone | Offline steps | Return before | Return after |
|---|---|---|---|
| Cal-QL | 250k | -277 | -175 |
| Cal-QL | 500k | -280 | -174 |
| Cal-QL | 750k | -300 | -172 |
| Cal-QL | 1M | -356 | -184 |
| IQL | 250k | -254 | -174 |
| IQL | 500k | -237 | -175 |
| IQL | 750k | -280 | -175 |
| IQL | 1M | -261 | -174 |

The return during pretraining gets worse with longer offline training, however the return after online training is almost the same for every checkpoint. Weight norm climbs steadily (Cal-QL about 145 to 216, IQL about 155 to 270). The before/after returns used different start states, so the gains are not reliable.

**LunarLander** (mean of 3 seeds):

| Backbone | Offline steps | Weight norm | Dead units | SRank | Return before | Return after |
|---|---|---|---|---|---|---|
| Cal-QL | 250k | 149 | 0.076 | 133 | -194 | -74 |
| Cal-QL | 500k | 180 | 0.076 | 135 | -173 | -95 |
| Cal-QL | 750k | 199 | 0.074 | 137 | -326 | -90 |
| Cal-QL | 1M | 215 | 0.075 | 137 | -466 | -76 |
| IQL | 250k | 76 | 0.090 | 173 | -71 | 223 |
| IQL | 500k | 95 | 0.090 | 176 | -93 | 199 |
| IQL | 750k | 112 | 0.094 | 178 | -187 | 171 |
| IQL | 1M | 124 | 0.099 | 179 | -168 | 163 |

Weight norm grows and the return before online training gets worse. Dead units and SRank barely move. After online training Cal-QL ends at about the same level irrespective of the offline length, and IQL ends lower the longer it trained offline.

### Commands

**Pendulum.**

```
cd Critic-Performance-Experiment-v1/Critic-Experiment-Pendulum-v1.0
python scripts/pipeline.py
```

This command collects the offline data, trains both backbones for 3 seeds (1M offline steps), runs the online fine-tuning from every checkpoint (250k steps), and draws the offline plot. The output goes to `results/`. The analysis is done by `results/results/run_merged_analysis.py`, which reads the `*_history.json` files and the `branches/` folder next to it and writes the plasticity plots, the offline sweep, the online improvement plot and `correlation_summary.json` there. The pipeline writes its output to `results/`, so put the script (and `plot_online_improvement.py`) in the same folder as those files, or move the files next to the scripts, then run `python run_merged_analysis.py` from that folder.

**LunarLander.**

```
cd Critic-Performance-Experiment-v1/Critic-Experiment-LunarLander-v1.0
python -c "import sys, torch; sys.path.insert(0, 'scripts'); import pipeline; pipeline.run_one('configs/lunarlander_cal_ql.yaml', 0, torch.device('cpu'))"
```

Each backbone and seed was run separately (6 runs), in parallel notebooks. The command was repeated with `lunarlander_iql.yaml` and with seeds 0, 1 and 2. Then put all six `*_history.json` files in `results/merged/` and all six `*_branches.json` files in `results/merged/branches/`, and run the analysis:

```
python results/run_merged_analysis.py
```

It writes the plasticity plots, the offline sweep, the online improvement plot and `correlation_summary.json` into `results/`.

---

## Diagnostic Interventions (v2)

The score here is the share of a random offset the critic failed to learn, where a lower score means it performed better. Three seeds, trained for 100k updates, saved at checkpoints of 10k, 50k and 100k steps.

| | Pendulum | LunarLander |
|---|---|---|
| New critics (median / worst) | 0.030 / 0.035 | 0.023 / 0.028 |
| Trained critics at 10k updates | 0.11 to 0.12 | 0.077 to 0.093 |
| Trained critics at 100k updates | 0.066 to 0.076 | 0.054 to 0.071 |
| Lost plasticity | all 9 | all 9 |

- **The loss is early.** It is worst at 10k updates, then partly recovers.
- **Adding a property to new critics:** switching units off, linearizing units, growing weights and lowering SRank each made new critics lose plasticity. Uneven layers did not. For growing weights and lowering SRank the control did too, so they do not isolate weight norm or SRank.
- **Removing a property from the worst learners, Pendulum**: Shrinking weights and outputs helped most (0.051). Removing dead or linearized units did not clearly help. Restoring even layers made it worse (0.093).
- **Removing a property, LunarLander** (plain score 0.064): shrinking weights and outputs gave 0.014. The control shrinks the outputs by changing only the last layer, so **output size, not the weights of the earlier layers, is what matters**. Removing dead or linearized units was not carried out, and even layers barely helped (0.058).

### Commands

**Pendulum.** One command trains, tests, makes the pushes and runs the analysis:

```
cd Critic-Performance-Experiment-v2/Critic-Experiment-Pendulum-v2.0
python run.py
```

It reads the offline buffer that the first experiment saved, at `Critic-Performance-Experiment-v1/Critic-Experiment-Pendulum-v1.0/results/results/pendulum_offline_buffer.npz` (the path is set in `config.yaml`), so that file must exist. If no critic has lost plasticity at 100,000 updates, it trains on to 250,000 by itself.

**LunarLander.** One run per seed, then one combining run:

```
cd Critic-Performance-Experiment-v2/Critic-Experiment-LunarLander-v2.0
python run.py --seed 0
python run.py --seed 1
python run.py --seed 2
python run.py --combine --from <the folders the three seed runs wrote>
```

The combining run tests the new critics, runs the watch test and the pushes, and writes the results. The pushes only run if some critic has lost plasticity at the final length (all 9 had in the saved results). If none has, it stops and prints `python run.py --seed N --updates 250000`: run that for each seed, then `--combine` again. `--from` is only needed if the seed runs happened in other folders or notebooks.

Both write to `results/`: `tests/`, `tests.csv`, `results.json` and `plots/`.

---

## Scale and Output-Layer Analysis (v3)

Scale means the size of the weights, hidden features and predictions. Two training setups are `plain` (normal training), and `scale_held` (rewards times `rho`=0.01, hidden weights kept at their starting size). Training is at 50,000 updates, saved at 7 checkpoints (500, 1,000, 2,000, 5,000, 10,000, 25,000, 50,000), with 3 seeds. 98 critics were tested per environment.

The score is the final error on the learning test of a random offset while keeping the prediction. The critic performed better if the score is lower.

| | Pendulum | LunarLander |
|---|---|---|
| New critics, full-size pattern (median / worst) | 0.011 / 0.019 | 0.006 / 0.008 |
| New critics, pattern times 0.01 (median / worst) | 0.152 / 0.176 | 0.034 / 0.050 |

| Updates | Pendulum plain | Pendulum scale held | LunarLander plain | LunarLander scale held |
|---|---|---|---|---|
| 500 | 0.131 | 0.144 | 0.007 | 0.033 |
| 1,000 | 0.176 | 0.146 | 0.009 | 0.032 |
| 2,000 | 0.216 | 0.140 | 0.013 | 0.039 |
| 5,000 | 0.149 | 0.088 | 0.030 | 0.045 |
| 10,000 | 0.159 | 0.118 | 0.047 | 0.041 |
| 25,000 | 0.125 | 0.122 | 0.066 | 0.036 |
| 50,000 | 0.114 | 0.123 | 0.069 | 0.027 |


**Changed copies of plain trained critics** (score, and share of the loss removed):

| Copy | Pendulum 10k | Pendulum 50k | LunarLander 10k | LunarLander 50k |
|---|---|---|---|---|
| trained, unchanged | 0.159 | 0.114 | 0.047 | 0.069 |
| new output layer | 0.032 (86%) | 0.041 (71%) | 0.010 (89%) | 0.009 (95%) |
| small weights | 0.190 (-21%) | 0.150 (-35%) | 0.043 (9%) | 0.067 (4%) |
| large weights | 0.207 (-32%) | 0.287 (-167%) | 0.017 (73%) | 0.035 (54%) |

**Changed new critics** (does adding scale to a new critic cause the loss?):

| Change | Pendulum | LunarLander |
|---|---|---|
| Large hidden features | 0.013, passes 0 of 3 | 0.006, passes 0 of 3 |
| Large output weights | 0.020, passes 0 of 3 | 0.010, passes 0 of 3 |
| Large predictions | 0.108, passes 1 of 3 | 0.207, passes 3 of 3 |

Unedited new critics score 0.014 on Pendulum and 0.003 on LunarLander.

**Main results**
1. Trained critics end up with a loss about 10 times worse than new ones. On Pendulum it appears early and partly recovers. On LunarLander it keeps growing.
2. The loss sits mainly in the output layer.
3. Large hidden features do not cause it, and large output weights alone do very little.
4. Output weights or old predictions are still unresolved. LunarLander leans towards old predictions, whereas on Pendulum neither copy brought learning back.
5. Holding scale down is unresolved, where some help on LunarLander, but none shown on Pendulum.

**Limits**
- The edit of large predictions needs output weights of 270 to 530, far above anything trained (at most about 8 on LunarLander and 15 on Pendulum).
- Scale held is judged on the shrunken pattern, which new critics also find hard to learn.
- Five learning rates are few. New critics do best at the highest rate tried.
- Single Pendulum scores moved by up to about 0.04 between runs, so differences of a few hundredths are not meaningful. LunarLander repeated exactly.
- One critic type, 3 seeds, one dataset per environment. More seeds and more critic types would provide better insight.

### Commands

Three seed runs and one baseline run can be run at the same time, each on its own cloud machine. On a single machine run them one at a time: each starts one worker process per CPU core, and starting several at once ran out of memory on Windows. Then one combining run builds the edits, tests them, runs the analysis and writes the results. Every command skips work that is already finished.

```
cd Critic-Performance-Experiment-v3/Critic-Experiment-Pendulum-v3.0
python run.py --seed 0
python run.py --seed 1
python run.py --seed 2
python run.py --baseline
python run.py --combine --from <the folders the earlier runs wrote>
```

For LunarLander do the same in `Critic-Performance-Experiment-v3/Critic-Experiment-LunarLander-v3.0`. `--from` is only needed if the earlier runs happened in other folders or notebooks. To train one setup by hand: `python train.py --setup plain --seed 0`.

---

## Re-running only the analysis

**Diagnostic Interventions and Scale and Output-Layer Analysis.** The saved tests are enough to recompute the tables, `tests.csv`, `results.json` and the plots without training anything. Copy the `tests/` and `train_logs/` folders from a saved result folder (for example `results/v3_pendulum/results/`) into the experiment's own `results/` folder, then run`python analyze.py`

**Offline-to-Online Baselines.** The saved history and branch files are enough to recompute the plasticity plots, the offline sweep, the online improvement plot and the correlations. On LunarLander run `python results/run_merged_analysis.py` from the environment folder. On Pendulum run `python run_merged_analysis.py` from `results/results/`. The Pendulum plasticity plots come out with the same numbers as the saved ones but without the title line the saved images have.
