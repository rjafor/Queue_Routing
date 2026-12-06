# Reinforcement Learning for Queue-Aware Compute Job Routing

## Research question

Under a fixed interaction budget, how do tabular Q-learning and Double DQN compare with shortest predicted completion time and highest immediate reward routing in normal and shifted workloads?

This project continues the Part 1 plan. The environment is a synthetic two-resource FIFO queue simulator, not a physical cluster. It is a single-agent Markov decision process with stochastic arrivals, deterministic service, capacity-constrained routing, and an admission option. A custom Gymnasium-style `reset`/`step` interface runs with or without the optional Gymnasium dependency.

## Quick start

**To verify the submitted experiment without retraining:**

```bash
python -m pip install -r requirements.txt
python verify_results.py
```

This checks the environment, verifies the ten final saved models against their policy tables, and replays all 720 held-out evaluation records. It does not overwrite the submitted outputs. The original experiment used Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0+cpu (see `results/configuration.json`). Other compatible versions may differ in numerical behavior.

### Optional full reproduction

Python 3.10+ recommended. The reported experiment ran on a CPU with NumPy and PyTorch; a GPU is unnecessary. Open a terminal in the extracted repository directory.

```bash
python -m pip install -r requirements.txt
python train.py --self-test
python train.py --steps 100000 --workers 4
python analyze.py
python audit_fairness.py
python make_demo.py
```

Use `--workers 1` or `--workers 2` if memory is limited. The final four commands overwrite corresponding results in `results/` and `demo/`. Keep a copy of the original results if desired. Training times vary by machine and software version. `make_demo.py` creates an offline HTML replay and PNG previews; it also creates the MP4 if FFmpeg is installed and available on PATH. The supplied MP4 already exists, so FFmpeg is not required to view the demonstration. Optional Gymnasium: `python -m pip install gymnasium`.

### Google Colab

Upload/extract the ZIP, enter the extracted `Queue_Routing_Repository` directory, and run the commands using `!python ...` in a notebook cell (rather than pasting the script itself into a cell). For example:

```python
!unzip -q /content/Queue_Routing_GitHub_Ready.zip -d /content/queue-routing
%cd /content/queue-routing
%pip install -r requirements.txt
!python train.py --self-test
!python train.py --steps 100000 --workers 2
!python analyze.py
!python audit_fairness.py
!python make_demo.py
```

## Demonstration without retraining

Open `demo/interactive_replay.html` in a browser. It is a self-contained replay of the first through final 1,000 slots of a held-out high-load workload (trace seed 3000; frozen RL training seed 11). Press Play or move the timeline slider. Three policies receive the same arrivals independently: shortest-time, Q-learning and Double DQN. Their remaining workloads, selected actions, immediate rewards, cumulative rewards, and accepted-job latency are displayed. The video `demo/queue_routing_demo.mp4` presents the first 40 consecutive slots, followed by a summary of the full 1,000-slot trace. This is an actual simulation-log replay; no live training or physical cluster is shown. It is silent so the student can narrate while keeping the webcam visible in the full presentation.

## Files

| File | Purpose |
|---|---|
| `train.py` | Queue environment, action masks, both RL methods, baseline policies, training and evaluation |
| `analyze.py` | Aggregate evaluation, confidence intervals, plateau rules, figures |
| `audit_fairness.py` | Supplemental class-level admission audit |
| `make_demo.py` | Recreate interactive replay and video from the measured trace |
| `requirements.txt` | Python dependencies |
| `results/configuration.json` | Exact configuration and software version information |
| `results/run.log` | Actual executed training and test progress |
| `results/validation.csv` | Learning progress and optimization diagnostics at fixed checkpoints |
| `results/heldout_test.csv` | 720 method/seed/scenario/trace evaluation records |
| `results/summary.csv`, `per_seed_metrics.csv` | Aggregate and seed-level metrics, including latency, rejection, utilization, resource cost |
| `results/paired_differences.csv`, `plateaus.csv` | Descriptive uncertainty intervals and plateau diagnostics |
| `results/class_rejection_summary.csv`, `class_rejection_per_seed.csv` | Small and large job rejection rates |
| `results/*_qtable.npy`, `*_model.pt`, `*_policy.npy` | Learned values/weights and frozen policy tables, including pilot artifacts |
| `results/*.png` | Original plots generated from the CSV logs |
| `results/demo_trace.csv` | Exact decisions underlying the replay |
| `demo/` | Offline HTML, 70-second MP4 and preview images |
| `presentation_guide.txt` | Narration and timing for the separately supplied PowerPoint deck |
| `verify_results.py` | Non-destructive verification of the ten trained models and 720 held-out evaluation records |
| `VERIFICATION.md` | Packaging verification and test scope |

## Experimental design and analysis

* State: `(CPU remaining workload, accelerator remaining workload, arrival class)`; maximum 507 discrete states. Workload is limited to 12 units per resource. Small-job service times are 2 CPU / 3 accelerator slots; large-job service times are 6 CPU / 2 accelerator slots. Each resource serves at most one unit per slot. All values are assumptions.
* Actions: route to CPU, route to accelerator, reject. Action 2 is a no-op without an arrival. Infeasible routing actions are masked during exploration, greedy action selection and target estimation.
* Reward: accepted job `2 - 0.2 * predicted_latency - resource_cost`; rejection `-2`; no arrival `0`. CPU cost 0.1, accelerator cost 0.4.
* Q-learning: alpha 0.10; Double DQN: two 64-unit ReLU layers, Adam 0.001, Huber loss, batch 64, buffer 20,000, gradient norm cap 10, update every 4 slots after 1,000-slot warm-up, target synchronization every 1,000 slots. Both use gamma 0.95 and epsilon decay from 1 to 0.05 over 80,000 interactions.
* Training: pilot seed 10 (10,000 slots per method); final seeds 11–15 (100,000 slots per method). The pilot used the proposed settings; no settings were changed. Time-limit resets occur every 1,000 slots. The Bellman target bootstraps from the pre-reset next state for the continuing-task interpretation.
* Validation: 5 fixed independent 1,000-slot traces (seeds 2000–2004), at step 0 and every 10,000 training slots.
* Test: frozen final checkpoints, 20 matched held-out traces (seeds 3000–3019) per scenario, each 1,000 slots. Normal: arrival p=0.65, small share 0.70; high load: p=0.90, share 0.70; changed mix: p=0.65, share 0.40. Two deterministic heuristics are evaluated on the same traces.
* Analysis: the mean of the 20 trace-level metrics is computed for each trained policy, then aggregated across the 5 independent training seeds. P95 latency is the mean of per-trace P95 values for accepted jobs. Rejection rate is per arrival, utilization is busy slots / all slots, and resource cost is per arrival. Baseline rows do not have seed variability. Paired reward differences against the best heuristic use a descriptive t interval with 4 degrees of freedom, conditional on these fixed traces; selection of the best heuristic and small seed count limit formal inference. Plateau: three consecutive validation scores within 0.05 of the final score, not proof of convergence.

## Observed findings

![Validation learning curves](results/learning_curve.png)

![Held-out reward comparison](results/test_rewards.png)

| Scenario | Shortest time | Immediate reward | Q-learning | Double DQN |
|---|---:|---:|---:|---:|
| Normal | 1.240 | 1.207 | 1.230 | 1.236 |
| High load | 0.306 | 0.251 | 0.966 | 0.823 |
| Changed mix | 1.080 | 1.082 | 1.067 | 1.049 |

Metric: mean reward per arrival. The normal-load hypothesis was not supported: neither RL method exceeded the best heuristic. Under high load, Q-learning achieved the highest reward but rejected 5.29% of arrivals. Double DQN achieved mean accepted-job latency of 4.67 slots and rejection of 0.18%, compared with 7.17 slots and 0.94% for shortest-time routing. All ten learned runs met the final plateau rule. Class-level rejection analysis identifies a trade-off: under high load Q-learning rejected 9.32% of large jobs and 3.57% of small jobs.

Limitations: fixed simulated service times/costs, synthetic arrivals, only two resources, limited training seeds, no outages or network delay. The class-level audit is a service-equity measure, not a demographic fairness test. The final project uses one dispatcher, not MARL; multi-dispatcher learning is a future extension. No hardware or deployment safety guarantee is made.



