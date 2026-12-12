# v2.2: the v2 experiment on LunarLanderContinuous

**Status:** written 2026-12-12. Not yet run.

The question, learning test, diagnostics, watch test, push tests and decision rules are those of
`../Critic-Experiment-Pendulum-v2.1/PLAN.md`. Only the differences are listed here.

## Differences from v2.1

| | v2.1 (Pendulum) | v2.2 (LunarLander) |
|---|---|---|
| data | v1.1's buffer | v1.2's buffer, copied to `data/` (20,000 transitions, identical in all six v1.2 runs) |
| points in the learning test | 256 | 1,024, in batches of 256 (with 256, new critics score 0.000) |
| how seeds run | one after another | one per notebook, in parallel, then one combine run |
| probes | run afterwards by hand | run at the end of the combine run |

## Running

    python run.py --seed 0     # seeds 1 and 2 in other notebooks, at the same time
    python run.py --combine --from <the three outputs>

A seed run trains to 100,000 updates and tests its three checkpoints. The combine run tests the 10 new
critics, runs the watch test, builds and tests the pushed critics, and runs the two probes.
If no critic has lost plasticity, the combine run says to train each seed on to 250,000.
Run the combine on the same kind of machine as the seeds: scores differ a little between machines.

## Known limits, in addition to v2.1's

- The push doses (PLAN.md section 9 of v2.1) were calibrated on Pendulum only, not on LunarLander.
- v2.1's run lost most plasticity before 10,000 updates, where no checkpoint is saved. v2.2 keeps the
  same checkpoints so the two runs can be compared.
- v2.1's conclusion table reads an early loss badly (it was written for a loss that grows with training).
  Read the scores and push results themselves.
- One dataset, one behaviour policy.

## On Kaggle

Upload `Critic-Experiment-LunarLander-v2.2.zip` as a private dataset. In each notebook run this cell, changing
only `ARGS`. Seed notebooks: `["--seed", "0"]`, `["--seed", "1"]`, `["--seed", "2"]`. Combine notebook:
add the three seed notebooks' outputs as inputs and use `["--combine", "--from", "/kaggle/input"]`.

```python
import glob, os, shutil, subprocess, sys

ARGS = ["--seed", "0"]

hits = glob.glob("/kaggle/input/**/lunarlander_offline_buffer.npz", recursive=True)
hits = [h for h in hits if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(h)), "run.py"))]
if not hits:
    raise SystemExit("v2.2 code not found under /kaggle/input")
dst = "/kaggle/working/v22"
if not os.path.exists(dst):
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), dst,
                    ignore=shutil.ignore_patterns("checkpoints", "results", "__pycache__"))
os.chdir(dst)
subprocess.run([sys.executable, "-u", "run.py", *ARGS], check=True)
```
