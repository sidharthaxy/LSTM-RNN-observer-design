# Lyapunov-Based LSTM Adaptive Observers for an Underactuated Cart–Pendulum

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scientific Stack](https://img.shields.io/badge/SciML-NumPy%20%7C%20SciPy-orange.svg)](#)
[![Simulated: Feedback 33-936S](https://img.shields.io/badge/Simulated-Feedback%2033--936S-green.svg)](#2-problem-statement-and-the-testbed)
[![Recorded: Feedback 33-200](https://img.shields.io/badge/Recorded-Feedback%2033--200-green.svg)](#12-evaluating-on-recorded-rig-data)
[![Tests](https://img.shields.io/badge/tests-139%2F139%20passing-brightgreen.svg)](#run-the-tests)

This repository estimates the unmeasured velocities of the Feedback Instruments 33-936S
cart–pendulum from its encoders alone. It also learns a model of the rig's dynamics while it
does so. It contains five learning observers (Approaches A–E), the classical baselines they are
compared with, a shared benchmark that runs all of them under identical conditions, and a tool
that replays recordings from the real rig through every model. The simulations use the parameters
of the 33-936S manual (§2). The rig recorded in the lab is a Feedback 33-200 mechanical unit with a
33-201 controller. These are most likely the units the manual itself describes: they carry the
manual's names, "Digital Pendulum mechanical unit" and "Digital Pendulum Controller". Its pendulum
and drive, however, differ from the manual's parameter values (§12.5).

Everything lives on this one branch. The original per-approach branches are kept unchanged as
history (§14.3).

---

## Index

**Start here**

- [simulation_instructions: every terminal command in one place](#simulation_instructions)
  - [Setup](#setup)
  - [Run the tests](#run-the-tests)
  - [Classical baselines](#classical-baselines)
  - [Approach A commands](#approach-a-commands)
  - [Approach B commands](#approach-b-commands)
  - [Approach C commands](#approach-c-commands)
  - [A vs C comparison command](#a-vs-c-comparison-command)
  - [Approach D commands](#approach-d-commands)
  - [Approach E commands](#approach-e-commands)
  - [Shared benchmark commands](#shared-benchmark-commands)
  - [Real-rig data commands](#real-rig-data-commands)
  - [Diagram commands](#diagram-commands)
  - [Everything, in order](#everything-in-order)
- [1. Overview: what was built and which approach is best](#1-overview-what-was-built-and-which-approach-is-best)
- [RIG_GUIDE.md: the real-rig sessions of 6 Nov – 2 Dec 2026, step by step, with how to rerun them](RIG_GUIDE.md)

**Background**

- [2. Problem statement and the testbed](#2-problem-statement-and-the-testbed)
  - [2.1 Sensor constraints](#21-sensor-constraints)
  - [2.2 Equations of motion](#22-equations-of-motion)
  - [2.3 Plant parameters](#23-plant-parameters)
  - [2.4 Analytic Jacobians](#24-analytic-jacobians)
- [3. Research lineage](#3-research-lineage)
- [4. Classical baselines and the architectural comparison matrix](#4-classical-baselines-and-the-architectural-comparison-matrix)
  - [4.1 Comparison matrix](#41-comparison-matrix)
  - [4.2 Baseline benchmark](#42-baseline-benchmark)
- [5. The common observer skeleton and its stability proof](#5-the-common-observer-skeleton-and-its-stability-proof)
  - [5.1 Problem setting](#51-problem-setting)
  - [5.2 Filter and observer](#52-filter-and-observer)
  - [5.3 Filter algebra and exact cancellation](#53-filter-algebra-and-exact-cancellation)
  - [5.4 An implementable adaptation law](#54-an-implementable-adaptation-law)
  - [5.5 Robustness: the RISE integral lemma](#55-robustness-the-rise-integral-lemma)

**The five approaches**

- [6. Approach A: black-box Lb-LSTM observer](#6-approach-a-black-box-lb-lstm-observer)
  - [6.1 Continuous-time LSTM](#61-continuous-time-lstm)
  - [6.2 Analytical Jacobians](#62-analytical-jacobians)
  - [6.3 Adaptation law and smooth projection](#63-adaptation-law-and-smooth-projection)
  - [6.4 Euler discretization](#64-euler-discretization)
  - [6.5 System identification stage](#65-system-identification-stage)
  - [6.6 Tuning guidelines](#66-tuning-guidelines)
  - [6.7 Results](#67-results)
- [7. Approach B: physics-informed PI-LSTM observer](#7-approach-b-physics-informed-pi-lstm-observer)
  - [7.1 Problem setting and Euler–Lagrange invariants](#71-problem-setting-and-eulerlagrange-invariants)
  - [7.2 Inertia sub-network: modified Cholesky parametrization](#72-inertia-sub-network-modified-cholesky-parametrization)
  - [7.3 Coriolis, gravity and friction sub-networks](#73-coriolis-gravity-and-friction-sub-networks)
  - [7.4 Observer](#74-observer)
  - [7.5 Jacobian engine and blockwise adaptation](#75-jacobian-engine-and-blockwise-adaptation)
  - [7.6 Discretization](#76-discretization)
  - [7.7 Design decisions](#77-design-decisions)
  - [7.8 Results](#78-results)
  - [7.9 Structure versus black box](#79-structure-versus-black-box)
  - [7.10 Limitations](#710-limitations)
- [8. Approach C: concurrent-learning Lb-LSTM observer](#8-approach-c-concurrent-learning-lb-lstm-observer)
  - [8.1 The persistence-of-excitation bottleneck](#81-the-persistence-of-excitation-bottleneck)
  - [8.2 Concurrent learning and the rank condition](#82-concurrent-learning-and-the-rank-condition)
  - [8.3 Architecture](#83-architecture)
  - [8.4 History stack: singular-value-maximizing recording](#84-history-stack-singular-value-maximizing-recording)
  - [8.5 Acceleration proxy: causal Savitzky–Golay differentiation](#85-acceleration-proxy-causal-savitzkygolay-differentiation)
  - [8.6 Adaptation laws](#86-adaptation-laws)
  - [8.7 Stability and convergence under concurrent learning](#87-stability-and-convergence-under-concurrent-learning)
  - [8.8 Validation under non-PE excitation](#88-validation-under-non-pe-excitation)
  - [8.9 Open-loop predictor benchmark](#89-open-loop-predictor-benchmark)
  - [8.10 Configuration](#810-configuration)
  - [8.11 Limitations](#811-limitations)
- [9. Approach D: physics-structured observer with integral concurrent learning](#9-approach-d-physics-structured-observer-with-integral-concurrent-learning)
  - [9.1 Results at a glance](#91-results-at-a-glance)
  - [9.2 Model: linear-in-parameters Euler–Lagrange structure](#92-model-linear-in-parameters-eulerlagrange-structure)
  - [9.3 Integral concurrent learning: no acceleration needed](#93-integral-concurrent-learning-no-acceleration-needed)
  - [9.4 Why the pendulum row needs a different regression](#94-why-the-pendulum-row-needs-a-different-regression)
  - [9.5 Adaptation law](#95-adaptation-law)
  - [9.6 Model order: why K = 1](#96-model-order-why-k--1)
  - [9.7 Validation](#97-validation)
  - [9.8 What D does not do better](#98-what-d-does-not-do-better)
  - [9.9 Configuration](#99-configuration)
  - [9.10 What D resolves](#910-what-d-resolves)
- [10. Approach E: hybrid of B and D](#10-approach-e-hybrid-of-b-and-d)
  - [10.1 What comes from each parent](#101-what-comes-from-each-parent)
  - [10.2 Why D fails on small swings, and the own-coordinate inertia freeze](#102-why-d-fails-on-small-swings-and-the-own-coordinate-inertia-freeze)
  - [10.3 Information-weighted blend of the two adaptation laws](#103-information-weighted-blend-of-the-two-adaptation-laws)
  - [10.4 Optional residual: B's dissipative friction LSTM](#104-optional-residual-bs-dissipative-friction-lstm)
  - [10.5 Stability and convergence (sketch)](#105-stability-and-convergence-sketch)
  - [10.6 Validation](#106-validation)
  - [10.7 What E does not do better](#107-what-e-does-not-do-better)
  - [10.8 Configuration](#108-configuration)
  - [10.9 Normalizing the instantaneous law (gain_norm)](#109-normalizing-the-instantaneous-law-gain_norm)

**Comparing them**

- [11. Shared benchmark: all approaches side by side](#11-shared-benchmark-all-approaches-side-by-side)
  - [11.1 Protocol](#111-protocol)
  - [11.2 Velocity reconstruction (cold start)](#112-velocity-reconstruction-cold-start)
  - [11.3 Transient behaviour and recovery from the plant change](#113-transient-behaviour-and-recovery-from-the-plant-change)
  - [11.4 Held-out prediction](#114-held-out-prediction)
  - [11.5 Improvement 2: remove the cart position from the black-box inputs](#115-improvement-2-remove-the-cart-position-from-the-black-box-inputs)
  - [11.6 Approach A vs Approach C](#116-approach-a-vs-approach-c)
  - [11.7 Improvement 3: model-free warm start](#117-improvement-3-model-free-warm-start)
  - [11.8 E with its rig settings](#118-e-with-its-rig-settings)
  - [11.9 Caveats](#119-caveats)
- [12. Evaluating on recorded rig data](#12-evaluating-on-recorded-rig-data)
  - [12.1 Recording folder](#121-recording-folder)
  - [12.2 Recording protocol (as run on 6 Nov 2026)](#122-recording-protocol-as-run-on-6-nov-2026)
  - [12.3 Running the evaluation](#123-running-the-evaluation)
  - [12.4 What is reported, and what it can show](#124-what-is-reported-and-what-it-can-show)
  - [12.5 Results of the 6 Nov 2026 session](#125-results-of-the-6-nov-2026-session)
  - [12.6 The observer in the rig's loops (26 Nov – 2 Dec 2026)](#126-the-observer-in-the-rigs-loops-26-nov--2-dec-2026)
- [13. Literature review and result cross-verification](#13-literature-review-and-result-cross-verification)
  - [13.1 Theory: points that need care](#131-theory-points-that-need-care)
  - [13.2 Published claims, checked against our results](#132-published-claims-checked-against-our-results)

**Reference**

- [14. Repository layout](#14-repository-layout)
  - [14.1 Directory tree](#141-directory-tree)
  - [14.2 File map](#142-file-map)
  - [14.3 Branch history](#143-branch-history)
- [15. References](#15-references)

**How to read the figures.** Every plot is followed by a short box that says what it shows and
what the result means. In the plots, RMSE is a root-mean-square error (lower is better). NMSE is
the mean-squared error divided by the variance of the truth: 1 means "no better than predicting
the average", and 0.01 means the error is 1 % of the signal's variance.

**A 1 ms lead in the velocity scores.** Each observer's update integrates one step, so the estimate
it returns at sample <i>k</i> is the state at sample <i>k</i> + 1. Every observer score in this README
compares it with sample <i>k</i>, a 1 ms lead; the dirty-derivative filters have no such lead.
- **The aligned scores:** the reproducibility scripts below (`experiments/run_rig_noise_lag_tracking.py`,
  `run_sim_position_tracking.py`, `run_rig_friction_tests.py`, `run_e_rig_options_sim.py`) score
  every replay both ways, and write the aligned scores to `results/`.
- **What alignment does:** it mostly favours the observers, E most consistently, so the published
  velocity errors are slightly pessimistic.
- **Where it matters most:** the rig's free swings, the fastest motion (E 10.2 → 8.8 mrad/s, D 13.0 →
  8.7). Elsewhere it changes the errors by a few per cent at most, and the published figures are kept.

---

## simulation_instructions

Every command below is run from the repository root, inside the virtual environment of
[Setup](#setup). All simulations are seeded, so each command reproduces the numbers in this
README on the environment that produced them. Offline analyses, rig analyses and position tracking
reproduce to 10<sup>−9</sup> across environments. Closed-loop simulations and online-learning replays
are sensitive to floating-point differences between Python and NumPy versions, so individual runs can
differ on another machine; the hardware results are recorded data and are unaffected. Runtimes were measured on an 8-core laptop.

Figures (`figures/`) are stored in the repository. Numerical outputs (`results/`) are not: each
experiment writes its own CSVs there when it runs.

### Setup

```bash
# 1. Get the code
git clone https://github.com/sidharthaxy/LSTM-RNN-observer-design.git
cd LSTM-RNN-observer-design

# 2. Create and activate a virtual environment (Python >= 3.10)
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. Install the dependencies: numpy, scipy, matplotlib, pandas, numba, pytest
pip install -r requirements.txt
```

The observers do **not** use PyTorch or TensorFlow. Every learning law is an analytical
differential equation, integrated with NumPy at 1 kHz.

**Thread setting.** The scripts that run many simulations in parallel (Approaches C, D, E and
the shared benchmark) set `OMP_NUM_THREADS=1` for their worker processes themselves. If you call
a module directly and it runs slowly, prefix the command with `OMP_NUM_THREADS=1`, as shown below
for Approach C. Without it, parallel runs fight over BLAS threads and can be many times slower.

### Run the tests

```bash
pytest -q                                   # all 139 tests, about 2 min
pytest -v                                   # the same, one line per test
```

Run the tests of one part only:

| Part | Command | Tests |
|:---|:---|---:|
| Testbed: plant, sensor noise, baselines, metrics | `pytest -q tests/test_plant.py tests/test_sensor_noise.py tests/test_baselines.py tests/test_metrics.py` | 19 |
| Approach A | `pytest -q tests/test_blackbox_lstm.py tests/test_jacobian_engine.py tests/test_extract_model.py` | 18 |
| Approach B | `pytest -q tests/test_pilstm.py tests/test_physics_informed_lstm.py` | 24 |
| Approach C | `pytest -q tests/test_cl_lstm_observer.py tests/test_point_history_stack.py` | 23 |
| Approach D | `pytest -q tests/test_pi_icl.py tests/test_history_stack.py` | 28 |
| Approach E | `pytest -q tests/test_hybrid.py` | 12 |
| Shared benchmark | `pytest -q tests/test_shared_benchmark.py` | 8 |
| Rig-data tool | `pytest -q tests/test_rig_data.py` | 7 |

### Classical baselines

Dirty derivative, Butterworth differentiator, continuous–discrete EKF and the shallow dynamic RNN
on the testbed (§4.2).

```bash
python scripts/run_benchmarks.py            # prints the RMSE / chattering table of §4.2
python scripts/visualize_baselines.py       # writes figures/baseline_estimation_comparison.png (Figure 1)
```

### Approach A commands

Black-box Lb-LSTM observer (§6).

```bash
# Validation: velocity estimation, digital twin, 5 initialization seeds.
# About 70 s. Writes figures/approach_a/*.png and results/approach_a/lblstm_frozen.npz
python experiments/run_blackbox_validation.py --seeds 5

# Same, with the actuator dead-zone and stiction switched on
python experiments/run_blackbox_validation.py --actuator-effects

# Score the frozen model saved by the validation run above as an open-loop digital twin
# on unseen inputs (§6.5)
python -m src.identification.extract_model --weights results/approach_a/lblstm_frozen.npz

# Dirty derivative vs shallow RNN vs Lb-LSTM on all three benchmark scenarios
# Writes figures/approach_a/estimation_error_norm.png (Figure 3)
python scripts/generate_three_scenario_comparison.py
```

Other options of `run_blackbox_validation.py`: `--t-final`, `--t-freeze` (≥ 20 s), `--seed`,
`--noise-seed`, `--no-plots`, `--fig-dir`, `--results-dir`.

### Approach B commands

Physics-informed PI-LSTM observer (§7).

```bash
# Extreme-condition benchmark against A, 5 seeds, plus all ablations of §7.8.6
# About 2.5 min. Writes figures/approach_b/*.png
python experiments/run_pilstm_validation.py --seeds 5 --ablations

# Stress run with the PCI-1711 dead-zone and 0.35 N Coulomb friction
python experiments/run_pilstm_validation.py --actuator-effects

# Mass step that leaves the pendulum inertia unchanged
python experiments/run_pilstm_validation.py --mass-only
```

Other options: `--t-final`, `--noise-seed`, `--no-plots`, `--fig-dir`, `--results-dir`.

### Approach C commands

Concurrent-learning Lb-LSTM observer (§8).

```bash
# Full validation: non-PE convergence study and the A-vs-C predictor benchmark.
# 14 training runs in parallel, about 80 s. Writes figures/approach_c/*.png and
# results/approach_c/predictor_benchmark.csv, predictor_summary.csv
python experiments/run_cl_validation.py --seeds 3

# Predictor benchmark only (per-seed CSV and median table)
OMP_NUM_THREADS=1 python -m src.identification.benchmark_predictor --seeds 3

# Benchmark trained on the single-frequency command instead of the decaying one
OMP_NUM_THREADS=1 python -m src.identification.benchmark_predictor --seeds 3 --scenario single_freq
```

Other options: `run_cl_validation.py --workers N --no-plots`;
`benchmark_predictor --t-final T --out FILE.csv`.

### A vs C comparison command

Approach A against Approach C on the shared benchmark (§11.6). It runs no simulation: it reads
the shared benchmark's CSVs in `results/shared_benchmark/`. The `results/` folder is not stored in
the repository, so on a fresh clone run the shared benchmark once first.

```bash
# Only needed once, if results/shared_benchmark/*.csv do not exist yet (about 20 min)
python experiments/run_shared_benchmark.py --seeds 5

# Prints the median table of §11.6 and writes figures/comparisons/a_vs_c.png (Figure 25).
# Also reruns A and C on S1-S3 with seed 0 (about 30 s) and writes
# figures/comparisons/a_vs_c_velocity_error.png (Figure 26); --bars-only skips that part.
python scripts/compare_a_c.py
```

### Approach D commands

Physics-structured observer with integral concurrent learning (§9).

```bash
# 5-seed benchmark against A and B on B's scenario: identification, free swing, figures.
# About 1 min. Writes figures/approach_d/*.png and results/approach_d/*.csv
python experiments/run_d_validation.py --seeds 5
```

Other options: `--workers N`, `--no-plots`.

### Approach E commands

Hybrid of B and D (§10).

```bash
# Three scenarios, B / D / E and the ablations, 5 seeds.
# About 20 min. Writes figures/approach_e/*.png and results/approach_e/*.csv
python experiments/run_e_validation.py --seeds 5

# One-minute smoke test of the pipeline (every scenario cut to 10 s; not for results)
RUN_E_QUICK=1 python experiments/run_e_validation.py --seeds 1
```

Other options: `--workers N`, `--no-plots`.

### Shared benchmark commands

All seven models (A, A-x, B, C, C-x, D, E) on all three scenarios, cold and warm start (§11).

```bash
# Full benchmark: 210 runs, about 20 min.
# Writes results/shared_benchmark/*.csv and figures/shared_benchmark/*.png
python experiments/run_shared_benchmark.py --seeds 5

# Run only some models and merge them into the saved CSVs (here: only E)
python experiments/run_shared_benchmark.py --only E

# Rerun only the warm-start runs and merge them (about 9 min)
python experiments/run_shared_benchmark.py --warm-only --workers 2

# Redraw the figures from the saved CSVs, without simulating
python experiments/run_shared_benchmark.py --plots-only

# Position tracking (§11.2): y - x_hat and true - x_hat for A-E, the benchmark's settings, 5 seeds,
# cold start; also prints the steady velocity RMSE as a check. About 15 min.
# Writes results/sim_position_tracking/
python experiments/run_sim_position_tracking.py

# E with its rig settings on S1-S3 (§11.8): six variants, 5 seeds, velocity and held-out prediction.
# About 30 min. Writes results/e_rig_options_sim/
python experiments/run_e_rig_options_sim.py
```

These two score each observer both against the sample it was returned at (this README's convention)
and against the sample it estimates (the 1 ms lead, see "How to read the figures").

Other options: `--workers N`, `--no-plots`.

### Real-rig data commands

Replays recordings from the physical rig through the observers (§12). At the rig, in MATLAB, run
`scripts/rig/rig_inputs.m` once to create every run's input, and `export_run(...)` from
`scripts/rig/export_run.m` after each run (§12.2). Then, on this computer:

```bash
# Evaluate the recordings of 6 Nov 2026 in data/rig/ with every approach (about 15 min)
python experiments/run_rig_evaluation.py --data data/rig --models A B C D E

# Characterise the rig from the same recordings: data integrity, loop and input check, angle sign,
# pendulum frequency and damping, break-away and friction (§12.5). About 20 s.
# Writes results/rig/characterisation.csv and figures/rig/characterisation.png
python scripts/rig/characterise_rig.py

# Automatic calibration (§12.5.5): one free swing and one two-tone run give B, D and E their inertia
# margin and starting friction and force terms, written as cal_ fields into the folder's metadata.txt.
# The evaluation then uses them instead of the hand-tuned values. --dry-run only prints them.
python scripts/rig/characterise_rig.py --calibrate run2_freeswing_trial2 run4_twotone_trial2 --dry-run

# Cart position as a black-box network input (§11.5): A, A-x, C, C-x on S1-S3 and three rig runs,
# 3 seeds, with cross-run prediction and the invariance test (about 5 min), then the full rig
# evaluation of §12.5.4 for the same four models (about 8 min). Writes results/ablation_cart_position/
python experiments/run_cart_position_ablation.py
python experiments/run_cart_position_ablation.py --rig-eval

# The closed-loop and balancing sessions of 26 Nov - 2 Dec 2026 (§12.6; RIG_GUIDE.md §5 lists all of them)
python scripts/rig/frozen_observer.py --compare data/rig_2026-12-02/run15_balance_obs.csv   # live vs Python
python experiments/analyze_rig_2026_11_30.py        # hanging closed loop, 30 Nov
python experiments/analyze_rig_2026_12_01.py        # clean damping and large-swing repeats, flag test, 1 Dec
python experiments/analyze_vendor_run13.py          # the vendor balancing controller rebuilt from its log
python experiments/analyze_balance_obs_run15.py     # balancing with the observer switched in (Figure 31)
python experiments/analyze_balance_obs_run16.py     # the catch on the observer, and its simulation (Figure 32)
python experiments/run_online_vs_frozen.py          # online vs frozen learning, all models (Figure 33), about 5 min

# Accuracy of the velocity reference itself (§12.4): each recording's angle band-limited to 20 rad/s
# as a known truth, re-quantized to encoder steps and passed through the reference. About 10 s.
# Writes results/reference_accuracy/
python experiments/run_reference_accuracy.py

# Velocity noise above 10 Hz and the chattering ratio against the rig's filter (§12.5.4), on all
# 14 runs: dirty derivative (tau = 0.02 and 0.05 s) and A-E with the rig settings, seed 0. The same
# replay also scores lag, bias and position tracking (§12.5.4). Every observer is scored both against
# the sample it was returned at (the README's convention) and against the sample it estimates (the
# 1 ms lead, see "How to read the figures"). About 10 min. Writes results/rig_noise_lag_tracking/
python experiments/run_rig_noise_lag_tracking.py

# Friction on the rig (§12.5.4): E's friction residual against E, and the four LSTM-memory tests
# (probe, error split, memory held, memory off in C's observer). About 20 min for all three parts;
# --part residual | memory | memory-off runs one. Writes results/rig_friction/
python experiments/run_rig_friction_tests.py

# For a NEW recording folder only: write a metadata template into it, then edit it
python experiments/run_rig_evaluation.py --template > data/<new folder>/metadata.txt

# Rehearsal: simulated runs in the rig file format, then evaluate them
python experiments/run_rig_evaluation.py --make-demo data/rig_demo
python experiments/run_rig_evaluation.py --data data/rig_demo
```

Outputs go to `results/rig/<folder>/` (`run_report.csv`, `velocity.csv`, `prediction.csv`,
`parameters.csv`) and `figures/rig/<folder>/summary.png`. Other options: `--workers N`,
`--no-plots`, `--demo-repeats N` (trials per run type in the rehearsal data). The models can be
any of `A A-x B C C-x D E`.

### Diagram commands

```bash
# Regenerate every block diagram (SVG plus editable .excalidraw) from figures/diagrams/src/*.json
python figures/diagrams/src/render_diagrams.py
```

The `.excalidraw` files open at [excalidraw.com](https://excalidraw.com) for editing.

### Everything, in order

```bash
pytest -q
python scripts/run_benchmarks.py
python scripts/visualize_baselines.py
python experiments/run_blackbox_validation.py --seeds 5
python scripts/generate_three_scenario_comparison.py
python experiments/run_pilstm_validation.py --seeds 5 --ablations
python experiments/run_cl_validation.py --seeds 3
python experiments/run_d_validation.py --seeds 5
python experiments/run_e_validation.py --seeds 5
python experiments/run_shared_benchmark.py --seeds 5
python scripts/compare_a_c.py
python figures/diagrams/src/render_diagrams.py
```

Roughly an hour in total, most of it in Approach E and the shared benchmark.

---

## 1. Overview: what was built and which approach is best

The simulated benchmark system is the **Feedback Instruments 33-936S digital cart–pendulum rig**,
interfaced through an **Advantech PCI-1711 DAQ card**. The rig recorded in the lab is a Feedback
33-200/33-201 with the same card (§12). In operation only the encoder positions
(<i>x</i>, θ) are available: discrete, quantized and noisy. Differentiating them directly
(dirty derivatives, high-gain observers) amplifies the encoder noise into high-frequency
chattering, which degrades closed-loop stabilization and wears the actuator. On recordings from the
real rig, the rig's own dirty-derivative filter is 10–40 times noisier than the observers here
(§12.5.4). In the rig's own balancing controller, the frozen E observer's velocity made the
pendulum's wobble 30–40 % smaller and the command chatter 10 times lower (§12.6).

This project develops **continuous-time neural adaptive observers** whose weight-adaptation laws
come from a **Lyapunov stability analysis**. They are not trained offline by backpropagation
through time. Each observer is a set of **ordinary differential equations** integrated online at
1 kHz with NumPy and SciPy. The analysis guarantees uniform ultimate boundedness (UUB) of the
estimation errors, and asymptotic convergence when the robust gain meets the condition derived
in §5.5.

All five approaches share one observer skeleton (§5). They differ in the learned model and in
how it adapts:

| | Approach | One-line idea | Section |
|:---|:---|:---|:---|
| A | Black-box Lb-LSTM | A continuous-time LSTM learns the whole acceleration field, with no physics | §6 |
| B | Physics-informed PI-LSTM | Sub-networks for inertia, Coriolis, gravity and friction, built so that the laws of mechanics hold for every weight value | §7 |
| C | Concurrent-learning Lb-LSTM | A's observer plus a memory of past data, so it keeps learning after the excitation fades | §8 |
| D | Physics-structured integral CL | A 15-parameter Euler–Lagrange model that is exact for the simulated rig, identified from integrated data without any acceleration estimate | §9 |
| E | Hybrid of B and D | D's model and memory, B's learning law in the directions the memory cannot resolve | §10 |

**Verdict in plain words.** The shared benchmark (§11) runs every approach on every scenario with
the same seeds and metrics.

- **Approach E is the best overall.** It has the lowest steady-state velocity error in all three
  scenarios, the best prediction on held-out inputs (2× to 56× better than the runner-up), and
  it identifies the simulated rig's inertia to within 0.3 %. It is not perfect: B still settles faster in
  the first 5 s of small-swing runs (§10.7), and its learning gain has only about a 3× margin
  to instability.
- **Physics structure is what makes a model generalize.** B, D and E predict unseen inputs one to
  four orders of magnitude better than the black boxes A and C (§11.4).
- **Approach A is a good velocity observer but not a model.** Its frozen weights do not predict
  unseen inputs (§6.7.4).
- **Approach C fixes part of A's problem.** It beats A on 0.5 s held-out prediction after
  weak, non-persistent excitation, and gains most when combined with removing the cart position from
  the inputs (§11.6). Without a change detector it is the worst after a plant change.
- **Approach D identifies the rig almost exactly when the data are rich**, but fails on small
  swings, where its pendulum-row scale runs away (§10.2). E repairs exactly this.
- **On the real rig E stays best, after seven changes (§12.5).** On recordings from the Feedback
  33-200 rig, the structured models with their simulation settings were the worst, and the black-box
  C was best. The structured models lacked things the simulated plant does not have: the pendulum's
  real frequency, a constant cart force, the drive's own friction compensation, protection against
  drift where the cart is not excited, an inertia margin small enough for this pendulum, and, for E, a
  way to learn the coupling from the pendulum's own equation instead of the cart's. With these, and
  with the gravity scale learned online instead of measured, E is tied with C for the best velocity
  estimate on the rig. Its median of 0.012 rad/s against C's 0.013 is a gap smaller than the error of
  the velocity reference itself, about 0.002 rad/s (§12.4); on the two-tone runs C's 0.018 against
  E's 0.020 is a tie too. E predicts unseen rig inputs about 30 times better than any other approach,
  a measurement that needs no velocity reference. It also identifies the coupling and the swing
  frequency within 3 % of their measured values. B could not
  be repaired: its instantaneous law alone cannot learn the coupling from these data. Every
  observer's velocity estimate is 10–40 times less noisy than the rig's dirty-derivative filter,
  and C and E track the swinging and driven runs without measurable lag. When the pendulum barely
  moves (the second half of the fading runs, about ±1°), the observers read its speed 25–40 % low
  and late, and a slower dirty derivative is more accurate than all of them (§12.5.4).
- **In the rig's loops, the frozen E works as a drop-in velocity source (§12.6).**
  - **On the lab PC:** frozen at the parameters it learned from one recording, it ran at 1 kHz,
    matching its offline version to 10<sup>−7</sup>.
  - **Hanging loops:** in the centring loop its pendulum-rate error was 3× lower and lag-free. The
    command was 6–23× quieter, with slightly weaker swing damping.
  - **Balancing:** in the vendor's upright controller it cut the wobble by 30–40 %, the cart motion
    2.6× and the chatter 10×. It also caught the pendulum on its own, with less margin to motor-gain
    errors than the vendor's derivative.
  - **Online learning:** learning online after deployment did not help on these data.

---

## 2. Problem statement and the testbed

Consider the general underactuated Euler–Lagrange system

$$\mathbf{M}(q)\ddot{q} + \mathbf{C}(q, \dot{q})\dot{q} + \mathbf{G}(q) + \mathbf{F}_f(\dot{q}) + \mathbf{\Delta}(q, \dot{q}, t) = \mathbf{B} u$$

with generalized coordinates $q = [x, \theta]^T \in \mathbb{R}^2$, actuator force
$u = F \in \mathbb{R}$, and state $\mathbf{x} = [x, \dot{x}, \theta, \dot{\theta}]^T = [x_1, x_2, x_3, x_4]^T \in \mathbb{R}^4$.

### 2.1 Sensor constraints

Only positions are measured, by optical encoders:

$$y(t) = \begin{bmatrix} x_m(t) \cr  \theta_m(t) \end{bmatrix} = \mathbf{H} \mathbf{x}(t) + \mathbf{v}(t) = \begin{bmatrix} x(t) \cr  \theta(t) \end{bmatrix} + \begin{bmatrix} v_x(t) \cr  v_\theta(t) \end{bmatrix}$$

where:

1. **Encoder noise.** $v_\theta \sim \mathcal{U}(-0.5^\circ, +0.5^\circ)$ and $v_x \sim \mathcal{U}(-0.2\text{ mm}, +0.2\text{ mm})$.
2. **Quantization.** The PCI-1711 quadrature counters discretize position: 4096 counts/m for the cart, 4096 counts/rev for the pendulum.
3. **Asymmetric dead-zone and stiction.** The drive amplifier has an asymmetric dead-band (+ 0.15 V forward, −0.12 V reverse) and static breakaway friction <i>F</i><sub>stiction</sub> ≈ 0.35 N.
4. **Unmodelled dynamics.** $\mathbf{\Delta}(q, \dot{q}, t)$ covers cable drag, track irregularities and velocity-dependent stiction.

These are the simulation's sensor and actuator models, and every simulated result uses them.
**Measured on the real rig** (§12.5.1, §12.5.3):

- **Noise.** The recorded signals carry quantization only, with no added noise. One angle count is
  0.18°, so the simulated angle noise of ±0.5° is pessimistic.
- **Resolution.** The cart moves in steps of 0.078 m per 1024 counts (about 13,100 counts/m). The
  angle moves in steps of 2048 counts/rev. Neither is 4096.
- **Break-away.** The cart starts moving at +0.15 V towards +x, as the dead-band above says, but
  already below 0.10 V towards −x. The simulated dead-band and stiction together need 0.325 V.
- **Friction compensation.** The vendor's DAC block adds its own compensation voltage along the
  command (0.1 V by default), which the simulation does not model.
- **Cart force.** The track pushes the cart steadily towards −x, as from a tilt of about 0.7°.

**Objective.** Reconstruct the full state $\hat{\mathbf{x}} = [\hat{x}, \hat{\dot{x}}, \hat{\theta}, \hat{\dot{\theta}}]^T$
and identify the unknown dynamics, without velocity chattering and with a guaranteed bound
$\lim_{t \to \infty} \Vert \mathbf{x}(t) - \hat{\mathbf{x}}(t)\Vert  \le \epsilon$.

### 2.2 Equations of motion

From the Feedback Instruments 33-936S manual [21]:

$$\begin{aligned}
(M + m)\ddot{x} + b\dot{x} + m l \ddot{\theta}\cos(\theta) - m l \dot{\theta}^2\sin(\theta) &= F \cr 
(I + m l^2)\ddot{\theta} - m g l \sin(\theta) + m l \ddot{x}\cos(\theta) + d\dot{\theta} &= 0
\end{aligned}$$

In matrix form:

$$\begin{bmatrix} M + m & m l \cos\theta \cr  m l \cos\theta & I + m l^2 \end{bmatrix} \begin{bmatrix} \ddot{x} \cr  \ddot{\theta} \end{bmatrix} = \begin{bmatrix} F - b\dot{x} + m l \dot{\theta}^2\sin\theta \cr  m g l \sin\theta - d\dot{\theta} \end{bmatrix}$$

$$\mathbf{M}(\theta) = \begin{bmatrix} M + m & m l \cos\theta \cr  m l \cos\theta & I + m l^2 \end{bmatrix},\qquad
\det(\mathbf{M}(\theta)) = (M + m)(I + m l^2) - (m l \cos\theta)^2 \gt 0 \quad \forall \theta \in \mathbb{R}.$$

Because $\det(\mathbf{M}(\theta)) \ge (M+m)(I+ml^2) - m^2 l^2 \gt 0$, the mass matrix is symmetric
positive definite everywhere in state space. The plant convention puts θ = 0 upright, so
the pendulum hangs at θ = π.

**Forward accelerations:**

$$\begin{aligned}
\ddot{x} &= \frac{(I + m l^2)\left[F - b\dot{x} + m l \dot{\theta}^2\sin\theta\right] - (m l \cos\theta)\left[m g l \sin\theta - d\dot{\theta}\right]}{\det(\mathbf{M}(\theta))} \cr 
\ddot{\theta} &= \frac{-(m l \cos\theta)\left[F - b\dot{x} + m l \dot{\theta}^2\sin\theta\right] + (M + m)\left[m g l \sin\theta - d\dot{\theta}\right]}{\det(\mathbf{M}(\theta))}
\end{aligned}$$

### 2.3 Plant parameters

| Parameter | Symbol | Nominal value | Units | Description |
|:---|:---:|:---:|:---:|:---|
| Cart mass | <i>M</i> | `2.4` | kg | Linear carriage mass |
| Pendulum mass | <i>m</i> | `0.23` | kg | Cylindrical rod mass |
| Centre of mass | <i>l</i> | `0.36` | m | Pivot to centre-of-mass distance |
| Pendulum inertia | <i>I</i> | `0.099` | kg·m² | Moment of inertia about the centre of mass (about the pivot: <i>I</i> + <i>m</i><i>l</i><sup>2</sup>) |
| Cart damping | <i>b</i> | `0.05` | N·s/m | Track viscous damping |
| Joint damping | <i>d</i> | `0.005` | N·m·s/rad | Pivot bearing viscous friction |
| Gravity | <i>g</i> | `9.81` | m/s² | Gravitational acceleration |
| Maximum force | <i>F</i><sub>max</sub> | `20.0` | N | Force at the ±2.5 V command limit (manual p. 7), i.e. about 8 N/V; the simulation's actuator model assumes 2 N/V (±10 V) |
| Track limits | <i>x</i><sub>lim</sub> | `0.5` | m | End-stop bumpers at ±0.5 m |

Derived values used throughout: <i>M</i> + <i>m</i> = 2.63 kg, <i>ml</i> = 0.083 kg·m, <i>I</i> + <i>m</i><i>l</i><sup>2</sup> = 0.129 kg·m²,
<i>mgl</i> = 0.812 N·m.

**These are the simulated rig's values, and they do not describe the pendulum recorded in the lab**
(§12.5.2):

- **Frequency.** The recorded pendulum swings at 5.48 rad/s, against 2.51 rad/s for the values
  above. That is ω<sup>2</sup> ≈ 30 instead of 6.3, equivalent to a pendulum 0.327 m long.
- **Construction.** It carries two arms on the same shaft, with a short length of rod above the
  pivot.
  - The manual shows the two arms (p. 3 and its Figures 1 and 3), but its table lists one set of
    values for "the pole", without saying whether they are per arm.
  - With two identical arms the swing frequency would be the same either way: mass and inertia
    double together. So the mismatch lies in the table's values, mainly the inertia of 0.099 kg·m²,
    not in the number of arms.
- **What E identifies there.** <i>I</i> + <i>m</i><i>l</i><sup>2</sup> = 0.029–0.047 kg·m², about a quarter of the 0.129
  above. <i>M</i> + <i>m</i> = 2.30–2.69 kg, consistent with 2.63.
- **Drive.** The drive gives about 8 N/V, the value of the <i>F</i><sub>max</sub> row. The
  simulation's actuator model assumes 2 N/V.

The pendulum and cart masses were not weighed. The track limits are the manual's value; the largest
recorded excursion was 0.294 m.

### 2.4 Analytic Jacobians

For extended Kalman filtering and linearized control, the Jacobian
$\mathbf{A} = \partial f/\partial \mathbf{x} \in \mathbb{R}^{4 \times 4}$ and the input vector
$\mathbf{B} = \partial f/\partial u \in \mathbb{R}^{4 \times 1}$ are derived in closed form:

$$\mathbf{A} = \begin{bmatrix}
0 & 1 & 0 & 0 \cr 
0 & \frac{\partial \ddot{x}}{\partial \dot{x}} & \frac{\partial \ddot{x}}{\partial \theta} & \frac{\partial \ddot{x}}{\partial \dot{\theta}} \cr 
0 & 0 & 0 & 1 \cr 
0 & \frac{\partial \ddot{\theta}}{\partial \dot{x}} & \frac{\partial \ddot{\theta}}{\partial \theta} & \frac{\partial \ddot{\theta}}{\partial \dot{\theta}}
\end{bmatrix}, \quad
\mathbf{B} = \begin{bmatrix}
0 \cr 
\frac{I + m l^2}{\det(\mathbf{M})} \cr 
0 \cr 
\frac{-m l \cos\theta}{\det(\mathbf{M})}
\end{bmatrix}$$

`tests/test_plant.py` checks every partial derivative against central finite differences to
10<sup>−5</sup>.

---

## 3. Research lineage

![Research lineage](figures/diagrams/research_lineage.svg)

**Diagram 1.** The published observers and controllers this project builds on (grey), and the five
approaches developed here.

The observers studied here descend from one line of work at the University of Florida's
Nonlinear Controls and Robotics group. Each step keeps the same observer skeleton:

- an auxiliary dynamic filter that manufactures a measurable error;
- a learned acceleration model;
- a robust sgn term.

Each step changes the model class and, with it, the adaptation law.

1. **Dinh, Kamalapurkar, Bhasin & Dixon (2014) [1]** introduced the skeleton. A shallow dynamic
   (recurrent) neural network estimates the unknown dynamics online, and a dynamic filter estimates
   the unmeasurable state. A Lyapunov analysis proves asymptotic convergence, validated in
   simulation and experiment on a **two-link robot manipulator**. This is the "shallow dynamic RNN"
   baseline of §4.
2. **Griffis, Patil, Makumi & Dixon (2023) [2]** replaced the shallow network with a **deep**
   recurrent network. Its adaptation law is driven by a filtered estimation error, which removes the
   full-state-feedback requirement.
3. **Griffis, Patil, Hart & Dixon (2024) [4]** moved the continuous-time LSTM of [3] into the
   observer of [1]. In an observer the true estimation error is not measurable, so the weights adapt
   on the measurable auxiliary error <i>e</i> = <i>x̃</i><sub>1</sub> + ν, which satisfies <i>r</i> = <i>ė</i> + α<i>e</i>.
   On a two-link manipulator the RMS velocity error fell by 41.13 % against the adaptive shallow RNN
   of [1] (0.2270 vs 0.3856 deg/s). **Approach A reproduces this observer.**
4. **Hart, Griffis, Patil & Dixon (2024) [5]** made the LSTM **physics-informed**: separate
   DNN + LSTM blocks estimate the inertia, Coriolis, potential and dissipation terms of the
   Euler–Lagrange equation. It is a tracking **controller**, not an observer. It reports 0.0185 rad
   RMS tracking error, 33.76 % better than a physics-informed DNN baseline, and it lists
   positive-definiteness of the learned inertia as future work. **Approach B carries this structure
   into A's observer and enforces that positive-definiteness by construction.**

> **Controller versus observer.** [3] and [5] adapt on <i>r</i> = <i>ė</i> + α<i>e</i> with
> <i>e</i> = <i>q</i> − <i>q</i><sub><i>d</i></sub>. That signal is measurable under full-state feedback. In an observer, <i>r</i> contains
> the unmeasured velocity error, so every law and robustness argument must be rewritten in terms of
> the measurable <i>e</i>. The observer version of the argument is in §5.4–§5.5.

**Table 1. The published lineage.**

| | Dinh et al. 2014 [1] | Griffis et al. 2023 [2] | Griffis et al. 2024 [4] | Hart et al. 2024 [5] |
|:---|:---|:---|:---|:---|
| Venue | *Neural Networks* 60 | IFAC-PapersOnLine 56(2) | IEEE L-CSS 8 | IEEE L-CSS 8 |
| Task | State observer | State observer | State observer | Tracking controller |
| Learned model | Shallow dynamic NN | Deep RNN | Continuous-time LSTM, all weights adapted | Euler–Lagrange-structured DNN + LSTM blocks |
| Signal driving adaptation | Implementable filter signals | Filtered estimation error | <i>e</i> = <i>x̃</i><sub>1</sub> + ν | <i>r</i> = <i>ė</i> + α<i>e</i> (measurable in control) |
| Guarantee claimed | Asymptotic | Asymptotic | Asymptotic, semi-global | Asymptotic tracking, semi-global |
| Benchmark | Two-link robot (simulation and experiment) | Numerical simulation | Two-link robot (simulation) | Two-link robot (simulation) |

[1], [4] and [5] all use a fully actuated manipulator. The underactuated cart–pendulum used here
is a new setting for this family, and it exposes an identifiability failure that cannot occur when
every coordinate is actuated (§9.4).

**Table 2. How the five approaches extend the lineage.** All five share the filter, feedback and
robust term of §5. They differ in the learned model and in how it adapts.

| | Model Φ̂ | Parameters | Adaptation | Rank condition imposed on | Needs <i>q̈</i> | True parameters exist | Handles a plant change |
|:---|:---|---:|:---|:---|:---:|:---:|:---|
| **A** Black-box Lb-LSTM | Continuous-time LSTM | 1440 | proj(ΓΦ<sup>′<i>T</i></sup><i>e</i>) | — | no | no | slowly |
| **B** Physics-informed PI-LSTM | Cholesky <i>M̂</i> ⪰ ε<sub><i>M</i></sub><i>I</i>, Christoffel <i>V̂</i><sub><i>m</i></sub>, $\hat G = \nabla\hat P$, dissipative <i>F̂</i> | 398 | Blockwise, kinetic metric | — | no | no | partially |
| **C** Concurrent-learning Lb-LSTM | As A | 1440 | A's law + point history stack [9], [10] | Readout only (32 of 1440) | yes (Savitzky–Golay proxy) | no | no (clings to old data) |
| **D** Physics-structured integral CL | Linear-in-parameters EL model | 15 | Instantaneous + integral CL [11] | **All** 15 | **no** | **yes** | **detects and re-identifies** |
| **E** Hybrid of B and D | D's model, with each joint's own-coordinate inertia terms frozen | 13 free | Integral CL on identified directions, B's instantaneous law on the rest | Not needed: weighted by information, direction by direction | **no** | **yes** | **detects and re-identifies** |

Approach E was built after the first round of the shared benchmark showed that B was the most
reliable estimator and D had the best model when the data were rich.

---

## 4. Classical baselines and the architectural comparison matrix

![Testbed and baselines](figures/diagrams/testbed_signal_flow.svg)

**Diagram 2.** Signal flow of the testbed. The actuator and encoder models sit between the commanded
input and the measurement. Every estimator, classical or adaptive, sees only the encoder signal and
the commanded input. The metrics compare its velocity estimate with the true state.

### 4.1 Comparison matrix

| Estimator | Formulation | Stability guarantee | Prior model required | PE condition needed? | Noise and chattering robustness | Primary weakness |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Dirty derivative filter** | 1st-order linear filter $\frac{s}{\tau_d s + 1}$ | Asymptotically stable filter poles | None | No | **Very poor** (chattering ratio &gt; 18 ×) | Strong high-frequency noise amplification; phase lag |
| **Butterworth differentiator** | 2nd-order band-pass $\frac{10^4 s}{s^2 + 70.7s + 10^4}$ | Hurwitz transfer function | None | No | **Moderate** (chattering ratio ≈ 3.0 ×) | Fixed bandwidth trades phase delay against noise cut-off |
| **Continuous–discrete EKF** | Nonlinear Riccati ODE + discrete update | Local exponential stability under small noise | Exact physical parameters (<i>M</i>, <i>m</i>, <i>l</i>, <i>I</i>, <i>b</i>, <i>d</i>) | No | **Good** (chattering ratio ≈ 2.9 ×) | Sensitive to unmodelled stiction and parameter drift |
| **Shallow dynamic RNN** (Dinh et al. 2014 [1]) | Continuous RNN + Lyapunov leakage | Semi-global uniform ultimate boundedness | Nominal plant structure | No (bounded weights) | **High** (chattering ratio ≈ 1.0 ×) | Limited capacity for long-term state dependencies |
| **A: Black-box Lb-LSTM** (§6) | Continuous-time LSTM ODE + Lyapunov update | Asymptotic if <i>k</i><sub><i>s</i></sub> meets the RISE bound; UUB as tuned | Black-box acceleration model | No | **High** (chattering ratio 1.0–1.6×) | Frozen model does not generalize to unseen inputs; implied inertia indefinite in 0.7–7 % of samples |
| **B: Physics-informed PI-LSTM** (§7) | EL-structured model: Cholesky inertia, Christoffel Coriolis, potential gravity, dissipative friction | As A; the learned model is passive by construction | Structural Euler–Lagrange properties | No | **High** (chattering ratio ≈ 1.06×; smallest seed-to-seed spread) | No improvement of the initial transient; inertia scale only partly identified (16 % error) |
| **C: Concurrent-learning Lb-LSTM** (§8) | Lb-LSTM + rank-conditioned history stack | As A for the state; with fixed gates, the readout converges to a neighbourhood of its stack least-squares fixed point | History stack of rich state–input pairs | **Relaxed** (no persistent excitation of the trajectory required) | **High** (same observer structure as A) | Stack management overhead; no change detector |
| **D: Physics-structured integral CL** (§9) | Linear-in-parameters EL model + integral concurrent learning | State and parameters converge with exact windows; UUB with noise | EL structure, joint types, input matrix | **Relaxed** (rank condition on all 15 parameters) | **High** (best steady velocity error when the data sweep the configuration space) | Larger initial transient; pendulum parameters loose with hanging-only data |
| **E: Hybrid of B and D** (§10) | D's model and integral CL, blended by information with B's instantaneous law | As D on the directions the data identify; bounded parameters elsewhere; UUB as tuned | EL structure, joint types, input matrix, serial-chain inertia structure | **Not needed** (information-weighted blend) | **High** (lowest steady θ̇ error in every benchmark scenario) | B is still faster in the first seconds of small-swing runs; instantaneous-gain margin about 3× |

The guarantee column states what the Lyapunov analysis actually delivers. Asymptotic
convergence needs the robust gain <i>k</i><sub><i>s</i></sub> above the RISE bound. Every tuned configuration runs
below it, because a larger <i>k</i><sub><i>s</i></sub> injects encoder noise, so the practical result is uniform
ultimate boundedness (§5.5).

### 4.2 Baseline benchmark

`python scripts/run_benchmarks.py` runs the four classical estimators under PCI-1711 noise and
asymmetric stiction (5000 steps at 1 kHz):

```text
================================================================================
FEEDBACK INSTRUMENTS 33-936S CART-INVERTED PENDULUM BENCHMARK TESTBED
Running Baseline Estimator Comparisons under PCI-1711 DAQ Noise & Stiction...
================================================================================

[+] Benchmark Completed across 4 Estimators (5000 time steps @ 1 kHz):
    - True plant states: x, x_dot, theta, theta_dot
    - Measurements: Optical Encoders with uniform noise & quantization
    - Non-linear effects: Asymmetric stiction deadband [+0.15V, -0.12V]

                     Cart_Pos_RMSE [m]  Cart_Vel_RMSE [m/s]  Theta_RMSE [rad]  Theta_Dot_RMSE [rad/s]  Vel_Chattering_Ratio  AngVel_Chattering_Ratio
Estimator                                                                                                                                           
Dirty_Derivative              0.000134             0.014140          0.005065                0.243687             18.964493              3545.064559
Butterworth_Diff              0.000134             0.004776          0.005065                0.135140              3.026037               547.372044
Continuous_EKF                0.000043             0.002251          0.001531                0.073982              2.911799               377.432751
Shallow_Dynamic_RNN           0.000149             0.000322          0.000782                0.003743              0.999903                10.893497

================================================================================
```

The chattering ratio is the total variation of the estimate divided by that of the truth, so 1
means no chattering.

![Baseline estimation comparison](figures/baseline_estimation_comparison.png)

**Figure 1.** The four classical baselines on the first 4 s of the testbed run. Rows from top: cart
position, cart velocity, pendulum angle, pendulum angular velocity. Black is the truth.

> **What it shows.** The two position rows (1 and 3) are measured, and every method follows them.
> The two velocity rows are *not* measured and must be estimated. For the cart velocity (row 2),
> all methods stay close to the truth. For the pendulum velocity (row 4), the dirty derivative
> (red) swings by ±0.5 rad/s around a true signal that never exceeds 0.1 rad/s. The Butterworth
> filter and the EKF are calmer but still noisy.
>
> **What it means.** The angle encoder's noise is large compared with the pendulum's slow motion,
> so differentiating it produces mostly noise. Only the shallow RNN, which is given the exact
> plant model, removes the chattering (ratio about 1, last row of the table). The rest of this
> project asks how close a *learning* observer can get to that without being given the model.

---

## 5. The common observer skeleton and its stability proof

All five approaches use the filter, the feedback χ and the robust term derived here. They
were first derived for Approach A, which follows Griffis et al. [4]. Each approach replaces only
the learned model Φ̂ and its adaptation law.

![Common observer structure](figures/diagrams/common_observer_block_diagram.svg)

**Diagram 3.** The observer structure shared by all five approaches. They differ only in the learned
model block and in the adaptation law. The dashed history stack exists in C, D and E.

### 5.1 Problem setting

For <i>n</i> measured generalized coordinates and <i>m</i> inputs,

$$\dot{x}_1 = x_2, \qquad \dot{x}_2 = g(x, u), \qquad y = x_1 + v,$$

with <i>g</i> unknown and <i>x</i><sub>2</sub> unmeasured. On the rig: $x_1 = [x,\ \theta]^T$,
$x_2 = [\dot x,\ \dot\theta]^T$, <i>u</i> = <i>F</i> (<i>n</i> = 2, <i>m</i> = 1). Every vector equation below
acts element-wise on the <i>n</i> channels.

### 5.2 Filter and observer

With the measurable error <i>x̃</i><sub>1</sub> = <i>y</i> − <i>x̂</i><sub>1</sub>:

$$\eta = p - (\alpha + k_r)\tilde x_1$$

$$\dot p = -(k_r + 2\alpha)p - \nu + ((\alpha + k_r)^2 + 1)\tilde x_1, \qquad p(0) = (\alpha + k_r)\tilde x_1(0)$$

$$\dot\nu = p - \alpha\nu - (\alpha + k_r)\tilde x_1, \qquad \nu(0) = 0$$

$$e = \tilde x_1 + \nu$$

The observer is

$$\dot{\hat x}_1 = \hat x_2, \qquad \dot{\hat x}_2 = \hat\Phi + k_s\thinspace \mathrm{sgn}(e) + \chi, \qquad \chi = -(3\alpha + k_r)\eta + (2 - \alpha^2)\tilde x_1 - \nu.$$

`sign_mode="tanh"` replaces sgn(<i>e</i>) with the boundary-layer approximation
$\tanh(e/\epsilon)$. Nothing in the filter requires the velocity.

> **Note on the <i>x̃</i><sub>1</sub> coefficient in χ.** Griffis et al. [4, Eq. (11)] print
> (α<sup>2</sup> + 2). With the filter exactly as written above, the cross terms of the Lyapunov
> derivative cancel **only for (2 − α<sup>2</sup>)**. The derivation follows, a SymPy check reproduces
> it, and `tests/test_blackbox_lstm.py` asserts it against the implemented vector field. With
> (α<sup>2</sup> + 2), a residual −2α<sup>2</sup> <i>x̃</i><sub>1</sub><sup><i>T</i></sup><i>r</i> remains. It is bounded and can be
> dominated with Young's inequality, but the cancellation is no longer exact. The printed variant
> is available as `chi_x1_coeff=alpha**2 + 2`.

### 5.3 Filter algebra and exact cancellation

**Derivation.** Define the unmeasurable filtered error <i>r</i> = <i>x̃</i><sub>2</sub> + α<i>x̃</i><sub>1</sub> + η,
with <i>x̃</i><sub>2</sub> = <i>x</i><sub>2</sub> − <i>x̂</i><sub>2</sub>.

1. **ν is a filtered copy of η.** Substituting <i>p</i> = η + (α + <i>k</i><sub><i>r</i></sub>)<i>x̃</i><sub>1</sub>
   into ν̇ gives ν̇ = η − αν.

2. **<i>e</i> is a filtered copy of <i>r</i>.** <i>ė</i> = <i>x̃</i><sub>2</sub> + η − αν = <i>r</i> − α<i>e</i>,
   so <i>r</i> = <i>ė</i> + α<i>e</i>. This is the RISE structure that lets sgn(<i>e</i>), a
   function of a *measurable* signal, act on the unmeasurable <i>r</i>.

3. **η dynamics.** Differentiate η and substitute <i>ṗ</i>, <i>p</i> and
   <i>x̃</i><sub>2</sub> = <i>r</i> − α<i>x̃</i><sub>1</sub> − η:

   ```math
   \dot\eta = -(k_r+2\alpha)\eta - \alpha(\alpha+k_r)\tilde x_1 + \tilde x_1 - \nu - (\alpha+k_r)\tilde x_2 = -(\alpha + k_r)\thinspace r - \alpha\eta + \tilde x_1 - \nu.
   ```

4. **<i>r</i> dynamics.** $\dot r = \dot{\tilde x}_2 + \alpha\tilde x_2 + \dot\eta$, with
   $\dot{\tilde x}_2 = g - \hat\Phi - k_s\thinspace \mathrm{sgn}(e) - \chi$:

   ```math
   \dot r = g - \hat\Phi - k_s\thinspace \mathrm{sgn}(e) - \chi - k_r r + (1 - \alpha^2)\tilde x_1 - 2\alpha\eta - \nu.
   ```

   Substituting χ:

   ```math
   \dot r = \underbrace{g - \hat\Phi - k_s\thinspace \mathrm{sgn}(e)}_{\text{learning + robust terms}} - k_r r - \tilde x_1 + (\alpha + k_r)\eta.
   ```

5. **Cancellation.** Take $V_0 = \tfrac12(\tilde x_1^T\tilde x_1 + \eta^T\eta + \nu^T\nu + r^Tr)$
   and use $\dot{\tilde x}_1 = r - \alpha\tilde x_1 - \eta$:

   ```math
   \begin{aligned} \dot V_0 ={}& \tilde x_1^T r - \alpha\Vert \tilde x_1\Vert ^2 - \tilde x_1^T\eta \cr &- (\alpha + k_r)\eta^T r - \alpha\Vert \eta\Vert ^2 + \eta^T\tilde x_1 - \eta^T\nu \cr &+ \nu^T\eta - \alpha\Vert \nu\Vert ^2 \cr &- k_r\Vert r\Vert ^2 - r^T\tilde x_1 + (\alpha+k_r)r^T\eta + r^T(g - \hat\Phi - k_s\thinspace \mathrm{sgn}(e)). \end{aligned}
   ```

   The pairs <i>x̃</i><sub>1</sub><sup><i>T</i></sup>η, η<sup><i>T</i></sup>ν, <i>x̃</i><sub>1</sub><sup><i>T</i></sup><i>r</i> and η<sup><i>T</i></sup><i>r</i> cancel exactly:

   ```math
   \dot V_0 = -\alpha\left(\Vert \tilde x_1\Vert ^2 + \Vert \eta\Vert ^2 + \Vert \nu\Vert ^2\right) - k_r\Vert r\Vert ^2 + r^T\left(g - \hat\Phi - k_s\thinspace \mathrm{sgn}(e)\right).
   ```

   Every term of χ is there to remove one cross term: −(3α + <i>k</i><sub><i>r</i></sub>)η removes
   η<sup><i>T</i></sup><i>r</i>, (2 − α<sup>2</sup>)<i>x̃</i><sub>1</sub> removes <i>x̃</i><sub>1</sub><sup><i>T</i></sup><i>r</i>, and −ν removes the
   ν leak from η̇. The filter's own coefficients
   ((α + <i>k</i><sub><i>r</i></sub>)<sup>2</sup> + 1 in <i>ṗ</i>, −(α + <i>k</i><sub><i>r</i></sub>) in ν̇) remove <i>x̃</i><sub>1</sub><sup><i>T</i></sup>η
   and η<sup><i>T</i></sup>ν.

### 5.4 An implementable adaptation law

The weights adapt on the measurable error: $\dot{\hat\theta} = \mathrm{proj}(\Gamma\thinspace \Phi^{\prime T}e)$
(§6.3). A law driven by <i>r</i>, as in the tracking controllers [3], [5], cannot be implemented here,
because <i>r</i> contains the unmeasured velocity error <i>x̃</i><sub>2</sub>. It is not needed either. The
argument is as follows.

Write <i>g</i> = Φ(ζ, <i>c</i>; θ<sup>∗</sup>) + ε on a compact set, with bounded ideal weights
θ<sup>∗</sup>, and split the mismatch as

$$g - \hat\Phi = N_2 + N_3,\qquad N_3 \triangleq \Phi^{\prime}\tilde\theta,\qquad N_2 \triangleq \big[\Phi(\zeta,c;\theta^\ast) - \Phi(\hat\zeta,\hat c;\theta^\ast)\big] + \mathcal O^2(\tilde\theta) + \varepsilon,$$

where θ̃ = θ<sup>∗</sup> − θ̂. Add $\tfrac{\alpha}{2}\tilde\theta^T\Gamma^{-1}\tilde\theta$
to the Lyapunov function. The projection property
θ̃<sup><i>T</i></sup>Γ<sup>−1</sup>(proj(τ) − τ) ≥ 0 [14] gives

$$\frac{d}{dt}\Big(\tfrac{\alpha}{2}\tilde\theta^T\Gamma^{-1}\tilde\theta\Big) \le -\alpha\thinspace e^TN_3.$$

Since <i>r</i> = <i>ė</i> + α<i>e</i>, the cross term <i>r</i><sup><i>T</i></sup><i>N</i><sub>3</sub> in <i>V̇</i><sub>0</sub> splits into
<i>ė</i><sup><i>T</i></sup><i>N</i><sub>3</sub> + α<i>e</i><sup><i>T</i></sup><i>N</i><sub>3</sub>. The measurable law cancels **only the α<i>e</i><sup><i>T</i></sup><i>N</i><sub>3</sub> half**. The
remainder <i>ė</i><sup><i>T</i></sup><i>N</i><sub>3</sub> is bounded, because θ̃ is bounded (by projection), and it is
dominated by the robust term through the integral bound of §5.5. The weight error is therefore
handled by boundedness and domination, not by an exact cancellation. Griffis et al. [4] use the
same law without projection.

> **Remark.** By integration by parts,
> $\int_0^t\Gamma\Phi^{\prime T}r = \Gamma\Phi^{\prime T}e\big|_0^t - \int_0^t\Gamma\dot\Phi^{\prime T}e + \alpha\int_0^t\Gamma\Phi^{\prime T}e$.
> An <i>r</i>-driven law could therefore be realized if Φ̇′ were computable, which needs <i>u̇</i>
> and the second derivatives of the network. It would restore the exact cancellation but could not be
> combined directly with projection, so it is not used.

### 5.5 Robustness: the RISE integral lemma

The observer injects <i>k</i><sub><i>s</i></sub> sgn(<i>e</i>), not sgn(<i>r</i>). The pointwise product
<i>r</i><sup><i>T</i></sup>(<i>N</i> − <i>k</i><sub><i>s</i></sub> sgn(<i>e</i>)) can be positive for any <i>k</i><sub><i>s</i></sub>, because <i>r</i> and <i>e</i> need not share
signs at a given instant, so choosing <i>k</i><sub><i>s</i></sub> larger than the disturbance does **not** give domination.
Domination holds in integral, because <i>e</i> is a filtered version of <i>r</i>. This is the lemma of
Xian et al. [6].

**Lemma 1 (RISE integral bound).** Let <i>r</i> = <i>ė</i> + α<i>e</i> with α &gt; 0. Let
$\lVert N_B\rVert \le \zeta_1$, $\lVert N_D\rVert \le \zeta_2$ and
$\lVert\dot N_B + \dot N_D\rVert \le \zeta_3$, and define
$L \triangleq r^T(N_B + N_D - k_s\thinspace \mathrm{sgn}(e)) - \alpha e^TN_D$. If

$$k_s \ge \max\Big\lbrace \zeta_1 + \zeta_2,\ \ \zeta_1 + \tfrac{1}{\alpha}\zeta_3\Big\rbrace ,$$

then $\int_0^tL\thinspace d\tau \le \zeta_b \triangleq k_s\lVert e(0)\rVert_1 - e(0)^T\big(N_B(0)+N_D(0)\big)$
for all <i>t</i> ≥ 0.

*Proof.* Substitute <i>r</i> = <i>ė</i> + α<i>e</i>; the α<i>e</i><sup><i>T</i></sup><i>N</i><sub><i>D</i></sub> terms cancel. Integrate
<i>ė</i><sup><i>T</i></sup>(<i>N</i><sub><i>B</i></sub> + <i>N</i><sub><i>D</i></sub>) by parts, use $\int_0^t\dot e^T\mathrm{sgn}(e) = \lVert e(t)\rVert_1 - \lVert e(0)\rVert_1$
and $\lvert e^Tv\rvert \le \lVert e\rVert_1\lVert v\rVert$:

$$\int_0^tL \le \lVert e(t)\rVert_1(\zeta_1+\zeta_2-k_s) + \alpha\int_0^t\lVert e\rVert_1\Big(\zeta_1+\tfrac{\zeta_3}{\alpha}-k_s\Big) + \zeta_b \le \zeta_b.\ ∎$$

With <i>N</i><sub><i>B</i></sub> = <i>N</i><sub>2</sub> and <i>N</i><sub><i>D</i></sub> = <i>N</i><sub>3</sub>, define $P(t) \triangleq \zeta_b - \int_0^tL\thinspace d\tau \ge 0$, so that
<i>Ṗ</i> = −<i>L</i>.

**Proposition 1 (convergence).** Let
$V = V_0 + \tfrac{\alpha}{2}\tilde\theta^T\Gamma^{-1}\tilde\theta + P$ and
$\xi = [\tilde x_1^T,\eta^T,\nu^T,r^T,\tilde\theta^T,\sqrt P]^T$. Suppose the bounds of Lemma 1 hold
while ξ is in the ball $\mathcal S = \lbrace \lVert\xi\rVert \lt \omega\rbrace$, <i>k</i><sub><i>s</i></sub> satisfies the lemma's
condition, and $\xi(0) \in \lbrace \lVert\xi\rVert \lt \sqrt{\beta_1/\beta_2}\thinspace \omega\rbrace$, where
$\beta_1\lVert\xi\rVert^2 \le V \le \beta_2\lVert\xi\rVert^2$. Then all signals stay bounded, and
<i>x̃</i><sub>1</sub>, η, ν, <i>r</i> → 0, hence <i>x̃</i><sub>2</sub> = <i>r</i> − α<i>x̃</i><sub>1</sub> − η → 0.

*Proof sketch.* By the cancellation of §5.3, §5.4 and <i>Ṗ</i> = −<i>L</i>, for almost all <i>t</i> with
$\xi \in \mathcal S$,

$$\dot V \le -\alpha\big(\lVert\tilde x_1\rVert^2 + \lVert\eta\rVert^2 + \lVert\nu\rVert^2\big) - k_r\lVert r\rVert^2.$$

So $\lVert\xi(t)\rVert \le \sqrt{\beta_2/\beta_1}\lVert\xi(0)\rVert \lt \omega$, and ξ stays in
$\mathcal S$. The closed loop is a Filippov differential inclusion because of sgn(<i>e</i>)
[15], [16], and the nonsmooth LaSalle–Yoshizawa corollary [8] gives
(<i>x̃</i><sub>1</sub>, η, ν, <i>r</i>) → 0. ∎

The result is semi-global: ω can be as large as desired, at the price of larger bounds and a
larger <i>k</i><sub><i>s</i></sub>. It gives **no** parameter convergence (<i>V̇</i> has no $-\lVert\tilde\theta\rVert^2$
term) and no exponential rate; an exponential variant needs a modified <i>P</i>-function [7]. Griffis et
al. [4] use that variant and obtain <i>k</i><sub><i>s</i></sub> ≥ κ<sub>1</sub> + κ<sub>2</sub> + (ακ<sub>2</sub> + κ<sub>3</sub>)/(α − 1)
with α &gt; 1.

**Operating regime of the tuned observers.** With $\tanh(e/\epsilon)$, or with <i>k</i><sub><i>s</i></sub> below the
lemma's bound, the conclusion weakens to uniform ultimate boundedness, with the residual set
shrinking as Φ̂ → <i>g</i>. **The tuned <i>k</i><sub><i>s</i></sub> = 0.2 is below the bound**: the unlearned
acceleration mismatch is of order $1\ \text{rad/s}^2$. All experiments in this repository
therefore run in the UUB regime. The linear feedback χ and the learned Φ̂ do the
work, and a larger <i>k</i><sub><i>s</i></sub> mostly injects noise (§6.6).

---

## 6. Approach A: black-box Lb-LSTM observer

Approach A implements the Lyapunov-based LSTM (Lb-LSTM) adaptive observer of **Griffis, Patil,
Hart & Dixon [4]** on the cart–pendulum. The LSTM treats the acceleration field <i>g</i>(<i>x</i>, <i>u</i>) as a
**complete black box**. It uses no mass, inertia, damping or kinematic structure. The only plant
knowledge it uses is the relative degree: positions are measured and <i>ẋ</i><sub>1</sub> = <i>x</i><sub>2</sub>. All
updates are analytical ODEs in NumPy, with no autograd.

- **Velocity estimation.** The observer cuts velocity error 7–15× compared with the dirty
  derivative and removes its chattering. The result holds across initialization seeds.
- **Online model fit.** During observation the adapted Φ̂ fits the true
  accelerations well: NMSE 0.05.
- **Identification.** The *frozen* weights do **not** generalize as a digital twin to
  unseen inputs: median one-step θ̈ NMSE is about 1 across seeds. The adaptation
  law learns what it needs to observe, not a globally valid model. §6.7.4 explains why, and
  why this motivates Approaches B and C.

![Observer block diagram, Approach A](figures/diagrams/approach_a_observer_block_diagram.svg)

**Diagram 4.** Block diagram of Approach A's observer. The auxiliary filter turns the measurable error
<i>x̃</i><sub>1</sub> into η and ν (§5.2). The linear feedback χ, the robust term and the LSTM
output Φ̂ add up to $\dot{\hat x}_2$, and two integrators give the estimates. Adaptation is
driven only by the measurable error <i>e</i>.

### 6.1 Continuous-time LSTM

The augmented input is
$\zeta = [\hat{x}_1^T,\ \hat{x}_2^T,\ u^T,\ \hat{h}^T,\ 1]^T \in \mathbb{R}^{d}$, with
<i>d</i> = 2<i>n</i> + <i>m</i> + <i>L</i> + 1. The gates and the instantaneous cell and hidden outputs are ([4], Eqs. 7–8)

$$f = \sigma_g(W_f^T\zeta),\quad i = \sigma_g(W_i^T\zeta),\quad c^\ast = \sigma_c(W_c^T\zeta),\quad o = \sigma_g(W_o^T\zeta)$$

$$c = f \odot \hat{c} + i \odot c^\ast, \qquad h = o \odot \sigma_c(c), \qquad \hat{\Phi} = W_h^T h,$$

and the continuous memory evolves as

$$\dot{\hat c} = -b_c\thinspace \hat c + b_c\thinspace (f\odot\hat c + i\odot c^\ast), \qquad \dot{\hat h} = -b_h\thinspace \hat h + b_h\thinspace (o\odot\sigma_c(c)),$$

where σ<sub><i>g</i></sub> is the logistic sigmoid, $\sigma_c = \tanh$, $W_{c,i,f,o}\in\mathbb{R}^{d\times L}$
and $W_h\in\mathbb{R}^{L\times n}$ [17].

![LSTM data flow](figures/diagrams/approach_a_lstm_dataflow.svg)

**Diagram 5.** Data flow through the continuous-time LSTM. The inputs are normalized and stacked with the
hidden memory and a bias into ζ (written <i>z</i> in the figure). The four gates produce the
instantaneous cell <i>c</i> and hidden output <i>h</i> (drawn <i>c̄</i>, <i>h̄</i>), and the readout gives
Φ̂. The memories <i>ĉ</i>, <i>ĥ</i> follow first-order ODEs. The dashed path is learning:
the measurable error <i>e</i> and the forward-pass quantities give Φ<sup>′<i>T</i></sup><i>e</i> in <i>O</i>(<i>p</i>) (§6.2), and the
adaptation law (§6.3) updates every weight block. The green note marks the cart-position input scale,
which the shared benchmark sets to zero (x-free variant, §11.5).

**Interpretation used here.** <i>ĉ</i> and <i>ĥ</i> are the recurrent *memory states*.
They are first-order low-pass copies of the cell and hidden outputs, the continuous-time
analogue of the one-step delay in a discrete LSTM. <i>c</i> and <i>h</i> are the *instantaneous*
outputs of the gate network. At each instant the LSTM is therefore a static map of
(ζ, <i>ĉ</i>). This is what gives Φ̂ a non-zero partial derivative with respect
to **every** weight block (§6.2). Had σ<sub><i>c</i></sub>(<i>ĉ</i>) been used in the output instead, the
Jacobian with respect to <i>W</i><sub><i>c</i></sub>, <i>W</i><sub><i>i</i></sub>, <i>W</i><sub><i>f</i></sub> would vanish identically.

**Input preconditioning.** In the code,
$\zeta = [s\odot([\hat x_1, \hat x_2, u] - \mu),\ \hat h,\ 1]$. The per-channel scale <i>s</i>
and offset μ are data normalization, not model knowledge. On the rig, μ is the mean
of the first second of encoder data. This matters: the pendulum hangs at
θ ≈ π, so without centring the informative ±0.4 rad variation rides on
a large offset. The gates then cannot resolve it with bounded weights. In the tuning
sweeps, uncentred configurations fit the training trajectory with frozen-weight
θ̈ NMSE 0.85–1.5; the chosen centred configuration reaches 0.06–0.13.

### 6.2 Analytical Jacobians

The parameter vector stacks column-major vecs:
$\theta = [\mathrm{vec}(W_c)^T, \mathrm{vec}(W_i)^T, \mathrm{vec}(W_f)^T, \mathrm{vec}(W_o)^T, \mathrm{vec}(W_h)^T]^T \in \mathbb{R}^{4dL + Ln}$
(1440 weights for <i>L</i> = 16). Holding (ζ, <i>ĉ</i>) fixed, with pre-activations
$a_\bullet = W_\bullet^T\zeta$ and $s = \partial h/\partial c = o \odot (1 - \tanh^2 c)$, the
gate sensitivities $\delta_\bullet = \partial h / \partial a_\bullet$ are

$$\delta_c = s \odot i \odot (1 - c^{\ast 2}),\qquad \delta_i = s \odot c^\ast \odot i \odot (1 - i),$$

$$\delta_f = s \odot \hat c \odot f \odot (1 - f),\qquad \delta_o = \tanh(c) \odot o \odot (1 - o).$$

Because $\partial a_\bullet / \partial\thinspace \mathrm{vec}(W_\bullet) = I_L \otimes \zeta^T$, the blocks
of $\Phi^{\prime} = \partial\hat\Phi/\partial\theta \in \mathbb{R}^{n\times p}$ are

$$\frac{\partial\hat\Phi}{\partial\thinspace \mathrm{vec}(W_\bullet)} = \big(W_h^T\thinspace \mathrm{diag}(\delta_\bullet)\big) \otimes \zeta^T \quad (\bullet \in \lbrace c,i,f,o\rbrace ), \qquad \frac{\partial\hat\Phi}{\partial\thinspace \mathrm{vec}(W_h)} = I_n \otimes h^T.$$

The observer only ever needs Φ<sup>′<i>T</i></sup><i>e</i>. The mixed-product rule
(<i>A</i> ⊗ ζ)(<i>e</i> ⊗ 1) = (<i>Ae</i>) ⊗ ζ turns that product into outer products,
so it costs <i>O</i>(<i>p</i>) without forming Φ′:

$$\big[\Phi^{\prime T} e\big]_{W_\bullet} = \mathrm{vec}\big(\zeta\thinspace (\delta_\bullet \odot W_h e)^T\big), \qquad \big[\Phi^{\prime T} e\big]_{W_h} = \mathrm{vec}(h\thinspace e^T).$$

`tests/test_jacobian_engine.py` checks the explicit Φ′ against central finite
differences (agreement to about 10<sup>−11</sup>, all five blocks non-degenerate) and checks the
fast product against Φ<sup>′<i>T</i></sup><i>e</i> to machine precision.

> **Layout convention.** With gates written as <i>Wz</i>,
> $W \in \mathbb R^{l_2\times l_1}$, and column-stacking vec, the factor above appears as
> (<i>z</i><sup><i>T</i></sup> ⊗ <i>I</i><sub><i>l</i><sub>2</sub></sub>). For the output gate:
> $\partial h/\partial\thinspace \mathrm{vec}(W_o) = D(\sigma_c(c))\thinspace D(\sigma_g^{\prime}(W_oz))\thinspace (z^T\otimes I_{l_2})$.
> Without that factor the result would be <i>l</i><sub>2</sub> × <i>l</i><sub>2</sub>, where an <i>l</i><sub>2</sub> × <i>l</i><sub>1</sub><i>l</i><sub>2</sub> matrix is
> needed. (<i>z</i><sup><i>T</i></sup> ⊗ <i>I</i><sub><i>l</i><sub>2</sub></sub>) and the <i>I</i><sub><i>L</i></sub> ⊗ ζ<sup><i>T</i></sup>
> used here are the same derivative in different memory layouts. A finite-difference check of the
> full set, in the <i>Wz</i> layout, agrees to 7.6 × 10<sup>−11</sup>.

> **Caveat: static-map Jacobian.** Φ′ differentiates the instantaneous map
> $(\zeta, \hat c) \mapsto \hat\Phi$ with the memories held fixed. It drops the dependence of
> <i>ĉ</i> and <i>ĥ</i> on θ through their ODEs, which backpropagation-through-time or
> real-time recurrent learning would keep. This is the standard choice in [4] and in the Lyapunov
> analysis, but it is an approximation of the true sensitivity, not the exact gradient.

### 6.3 Adaptation law and smooth projection

$$\dot{\hat\theta} = \mathrm{proj}\left(\Gamma\thinspace \Phi^{\prime T} e\right), \qquad \Gamma = \mathrm{diag}(\gamma_g I_{4dL},\ \gamma_h I_{Ln}).$$

The projection uses the convex boundary function
$f(\theta) = \dfrac{(1+\epsilon_p)\Vert \theta\Vert ^2 - \bar W^2}{\epsilon_p\bar W^2}$, which is
zero at $\Vert \theta\Vert  = \bar W/\sqrt{1+\epsilon_p}$ and one at $\Vert \theta\Vert  = \bar W$
(Pomet & Praly [13]; Lavretsky & Wise [14]):

$$\mathrm{proj}(\tau) = \begin{cases} \tau - f(\theta)\thinspace \dfrac{\Gamma\theta\thinspace \theta^T\tau}{\theta^T\Gamma\theta} & f(\theta) \gt 0 \text{ and } \theta^T\tau \gt 0, \cr [4pt] \tau & \text{otherwise.}\end{cases}$$

The operator is Lipschitz. It leaves τ untouched in the interior and removes exactly
the outward radial component on the outer sphere, so $\Vert \hat\theta(t)\Vert  \le \bar W$ for the
continuous flow. It also preserves the Lyapunov inequality
θ̃<sup><i>T</i></sup>Γ<sup>−1</sup>(proj(τ) − τ) ≥ 0 for $\Vert \theta^\ast\Vert  \le \bar W/\sqrt{1+\epsilon_p}$.

Initialization: gate weights are $\mathcal N(0, 0.5^2)$ and <i>W</i><sub><i>h</i></sub>(0) = 0, so that
Φ̂(0) = 0 (no prior model). Random gates are necessary. With all weights at zero,
$h \equiv 0$ and $\Phi^{\prime T}e \equiv 0$, and nothing would ever adapt.

### 6.4 Euler discretization

The observer is a continuous ODE in
<i>X</i> = (<i>x̂</i><sub>1</sub>, <i>x̂</i><sub>2</sub>, <i>p</i>, ν, <i>ĉ</i>, <i>ĥ</i>, θ̂), of dimension
4<i>n</i> + 2<i>L</i> + <i>p</i> = 1480. Between DAQ samples the measurement and input are zero-order held,
and the ODE is integrated by forward Euler with <i>n</i><sub><i>s</i></sub> sub-steps of Δ = <i>T</i><sub><i>s</i></sub>/<i>n</i><sub><i>s</i></sub>:

$$X_{j+1} = X_j + \Delta\thinspace  F(X_j,\ y_k,\ u_k), \qquad j = 0, \dots, n_s - 1, \qquad \hat\theta \leftarrow \hat\theta\cdot\min\negthinspace \big(1,\ \bar W / \Vert \hat\theta\Vert \big).$$

Why Euler is adequate here:

- **Linear error modes.** With Φ̂ = <i>g</i> and <i>k</i><sub><i>s</i></sub> = 0, the per-channel error system
  in (<i>x̃</i><sub>1</sub>, <i>x̃</i><sub>2</sub>, <i>p</i>, ν) has eigenvalues
  $\lbrace -4.03 \pm 0.08j,\ -5.97 \pm 11.95j\rbrace$ at α = 4, <i>k</i><sub><i>r</i></sub> = 8. Hence
  $`\Delta|\lambda|_{\max} = 0.013 \ll 2`$ at $`T_s = 1`$ ms. The memory filters contribute
  $`\Delta b_{c,h} = 0.005`$.
- **Discontinuous feedback.** sgn(<i>e</i>) is discontinuous, so higher-order
  Runge–Kutta gains no accuracy. Its discrete effect is a ripple of amplitude about
  <i>k</i><sub><i>s</i></sub>Δ = 2 × 10<sup>−4</sup> in <i>x̂</i><sub>2</sub>, far below the noise floor. This is why the
  sgn and tanh variants give nearly identical chatter ratios.
- **Projection overshoot.** Invariance of the ball holds for the flow, but one Euler step
  can overshoot it by <i>O</i>(Δ). The radial rescale after each step
  (`LyapunovAdaptationLaw.enforce_bound`) is a discretization safeguard only; it never
  activates in the reported runs ($\Vert \hat\theta\Vert  \approx 19 \lt \bar W = 40$).
- **Sub-stepping.** `n_substeps > 1` is needed only if gains are raised until
  $T_s|\lambda|_{\max}$ approaches 1.

The digital twin (§6.5) is smooth, with no sgn term, so it uses classical RK4. Approaches B–E use
the same discretization (forward Euler, one sub-step, radial rescale per parameter block).

### 6.5 System identification stage

`src/identification/extract_model.py` runs four steps:

1. **Freeze** θ̂ at <i>t</i><sub>freeze</sub> ≥ 20 s. `freeze_observer` refuses
   earlier times. The experiment reports both <i>t</i> = 20 s and <i>t</i> = 50 s.
2. **Decouple** the LSTM from the observer feedback. The filter (<i>p</i>, ν), χ, the
   robust term and adaptation are dropped. What remains is the autonomous model
   $\dot x_1 = x_2,\ \dot x_2 = \hat\Phi(\zeta, \hat c; \theta_{\text{frozen}})$ plus the
   <i>ĉ</i>, <i>ĥ</i> memory ODEs. Here ζ is built from the twin's own states, and
   the memory is relaxed to its equilibrium at the initial condition.
3. **Drive** the twin open loop with inputs absent from the adaptation data, starting from
   rest at the hanging equilibrium:
   - a step doublet: ±1 N for 1 s each, 8 s horizon;
   - a linear chirp: 0.3 → 1.2 Hz, 1 N, cosine-ramped, 15 s horizon.
4. **Score** the twin two ways. *Free-running state MSE* is the digital-twin metric.
   *One-step acceleration MSE/NMSE*, with Φ̂ evaluated on the true states,
   isolates model error from integrator drift. NMSE = MSE / Var(truth), so predicting zero
   scores about 1.

### 6.6 Tuning guidelines

These were tuned on the 50 s validation trajectory, **never on the identification test
inputs**. Defaults are in `LbLSTMObserverConfig`. Approaches B–E keep α, <i>k</i><sub><i>r</i></sub> and <i>k</i><sub><i>s</i></sub>.

| Gain | Default | Role and guidance |
|:---|:---:|:---|
| α | 4 | Rate of <i>e</i>, ν, <i>x̃</i><sub>1</sub> (<i>ė</i> = −α<i>e</i> + <i>r</i>). Sets two of the four error poles at ≈ −α. Raise it for faster transients, at the cost of noise gain. |
| <i>k</i><sub><i>r</i></sub> | 8 | Damping of <i>r</i>. With α, sets the complex pair ($\lvert\lambda\rvert \approx 13$ rad/s), i.e. the observer bandwidth and its noise gain. **Γ must scale with this bandwidth**: α = 3, <i>k</i><sub><i>r</i></sub> = 6 with the same Γ drove θ̂ to the projection boundary and diverged. |
| <i>k</i><sub><i>s</i></sub> | 0.2 | Robust sgn gain. Theory wants $k_s \gt \lVert N\rVert_\infty + \lVert\dot N\rVert_\infty/\alpha$. In practice, because <i>e</i> is dominated by encoder noise, a larger <i>k</i><sub><i>s</i></sub> adds noise (0.5 was worse). Keep it small and let Φ̂ learn. |
| ε (tanh) | 0.005 | Boundary layer. Set it at about the size of the <i>e</i> noise. The sgn and tanh variants perform alike here (§6.4). |
| γ<sub><i>h</i></sub> (readout) | 300 | The dominant learning channel. The signal <i>e</i> has DC gain of roughly 1/(α<i>k</i><sub><i>r</i></sub>) from the mismatch, so γ<sub><i>h</i></sub> must be large (10<sup>2</sup> to 10<sup>3</sup>). Above about 1500, individual seeds diverge to the projection boundary. |
| γ<sub><i>g</i></sub> (gates) | 30 | Much smaller than γ<sub><i>h</i></sub>. Gate weights drift only about 0.6 (vs about 4 for <i>W</i><sub><i>h</i></sub>) over 50 s. Gates above about 50 combined with γ<sub><i>h</i></sub> ≥ 1000 destabilize the loop. |
| $b_c,\ b_h$ | 5 | Memory bandwidth [1/s]. Place it near or above the excitation band (1.5–3 rad/s). Results change little over <i>b</i> ∈ [1, 10]. |
| <i>W̄</i>, ε<sub><i>p</i></sub> | 40, 0.1 | Choose <i>W̄</i> about 2× the expected $\lVert\theta^\ast\rVert$. Here $\lVert\hat\theta\rVert$ settles near 19 (dominated by the random gate initialization). |
| <i>L</i> | 16 | <i>L</i> = 8 halves the parameters but gives 3× worse cart-velocity error and unstable twins. |
| $s,\ \mu$ | see §6.1 | Scale each signal to about ±1 over its expected range. Centre using measured data. Essential for the angle channel. |

**Tuning procedure:**

1. Fix α and <i>k</i><sub><i>r</i></sub> from the desired bandwidth with Γ = 0.
2. Raise γ<sub><i>h</i></sub> until the online acceleration NMSE stops improving.
3. Add a small γ<sub><i>g</i></sub>.
4. Check at least five initialization seeds. The failure mode is abrupt: $\lVert\hat\theta\rVert$ jumps to <i>W̄</i>.

### 6.7 Results

#### 6.7.1 Scenario

`python experiments/run_blackbox_validation.py --seeds 5`. This is scenario S1 of the shared
benchmark (§11.1).

- **Excitation.** <i>u</i>(<i>t</i>) = 2.0 sin(1.5<i>t</i>) + 1.2 cos(3.0<i>t</i>) open loop, 50 s at 1 kHz.
- **Noise.** Encoder noise U(±0.5°) on θ, plus the testbed's ±0.2 mm cart noise and
  4096-count quantization.
- **Initial state.** The pendulum starts 0.4 rad from the *hanging* equilibrium, because the
  upright one is open-loop unstable under a prescribed open-loop input. The cart starts at
  <i>v</i><sub>0</sub> = −2/(1.5(<i>M</i> + <i>m</i>)), the velocity that cancels the secular drift of 2 sin(1.5<i>t</i>) on a
  free cart; otherwise it hits the ±0.5 m bumpers.
- **Actuator effects** (dead-zone and stiction) are **off** by default. Their asymmetric
  dead-band biases the net force and pushes the open-loop cart into the bumper.
  `--actuator-effects` enables them.
- **Observer inputs.** All observers receive the encoder data and the *commanded* force.

#### 6.7.2 Velocity estimation (seed 0)

| Estimator | RMSE <i>ẋ</i> [m/s] | RMSE θ̇ [rad/s] | SS RMSE <i>ẋ</i> | SS RMSE θ̇ | SS mean $\lVert x_2-\hat x_2\rVert$ | Chatter <i>ẋ</i> | Chatter θ̇ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Lb-LSTM (sgn)** | 0.0225 | 0.0266 | **0.0024** | **0.0167** | **0.0137** | 1.02 | 1.64 |
| Lb-LSTM (tanh) | 0.0232 | 0.0266 | 0.0061 | 0.0166 | 0.0150 | 1.00 | 1.60 |
| Shallow RNN (Dinh et al. [1]) | 0.0241 | 0.0037 | 0.0004 | 0.0038 | 0.0030 | 1.00 | 1.37 |
| Dirty derivative (τ<sub><i>d</i></sub> = 20 ms) | 0.0184 | 0.2452 | 0.0171 | 0.2444 | 0.2116 | 13.7 | 337 |

SS means <i>t</i> ≥ 20 s. Chatter is total variation of the estimate divided by that of the
truth, so 1 means no chattering. Bold marks the best of the learning observers.

- The Lb-LSTM's full-horizon <i>ẋ</i> RMSE is transient-dominated. It starts at
  <i>x̂</i><sub>2</sub> = 0 against a true −0.51 m/s and needs about 1 s to converge, while the
  dirty derivative locks on within 50 ms.
- **The shallow RNN is not black box.** It integrates the exact nominal plant model and
  learns only a residual, so it bounds what model knowledge buys. The black-box Lb-LSTM
  closes most of the gap between the dirty derivative and that bound, with no parameters.
- **Online model fit** (<i>t</i> ≥ 20 s): the NMSE of Φ̂ against <i>g</i> is 0.047 for <i>ẍ</i> and
  0.048 for θ̈.

![Tracking](figures/approach_a/tracking_trajectories.png)

**Figure 2.** Estimated against true velocities on S1, seed 0. Left: the first 5 s. Right: the last
5 s. Top: cart velocity. Bottom: pendulum angular velocity.

> **What it shows.** In the first half-second the Lb-LSTM (blue) starts from zero while the cart
> is already moving at −0.5 m/s. It overshoots to about −0.63 m/s, then locks onto the truth by
> about 1 s. The dirty derivative (orange) follows the cart at once but is a wide noisy band
> around the pendulum velocity. In the last 5 s the Lb-LSTM and shallow RNN lie on top of the
> dashed truth in both channels.
>
> **What it means.** The learning observer needs about a second to settle, because its model
> starts empty. After that it gives a clean pendulum velocity, which differentiation cannot.

![Error norm across all three scenarios](figures/approach_a/estimation_error_norm.png)

**Figure 3.** Size of the velocity-estimation error (100 ms RMS, log scale) for the dirty derivative,
the shallow RNN and the Lb-LSTM on all three benchmark scenarios S1–S3 (§11.1). Produced by
`scripts/generate_three_scenario_comparison.py`.

> **What it shows.** The dirty derivative's error is flat at about 0.25 (S1, S3) and 0.5 (S2,
> where the encoder noise is doubled) for the whole run. The Lb-LSTM starts near 0.4 and falls
> within seconds to 0.01–0.05, settling further by the 20 s mark. The shallow RNN, which is given
> the exact plant model, sits lower still, at 0.002–0.01. On S2 the shallow RNN's error rises
> after the +50 % mass step at 25 s, because its fixed model is now wrong; the Lb-LSTM shows no
> lasting rise.
>
> **What it means.** In every scenario, the black-box observer is about ten times more accurate
> than differentiation, without being told anything about the plant. It stays about 3–5× behind
> an observer that knows the exact model. The swing-through S2 is the hardest scenario for it.

![Phase plane](figures/approach_a/phase_plane.png)

**Figure 4.** Phase portraits after 20 s: velocity against position for the cart (left) and the
pendulum (right). Blue: estimate. Dashed: truth.

> **What it shows.** For the cart, the estimated orbit lies exactly on the true one. For the
> pendulum, it follows every loop of the true trajectory with a small high-frequency wiggle.
>
> **What it means.** The estimate traces the correct trajectory through state space, not just
> the right numbers on average. The wiggle is the residual pendulum error of about 0.02 rad/s
> left by the 0.5° encoder noise.

![Weight norm](figures/approach_a/weight_norm.png)

**Figure 5.** Top: the size of all 1440 weights, of the gate weights and of the readout <i>W</i><sub><i>h</i></sub>, against
the projection bound <i>W̄</i> = 40 (dashed; dotted: where projection begins to act). Bottom: how
far each block has moved from its initial value.

> **What it shows.** The total weight norm stays near 19, far below the bound, so projection
> never activates. Almost all of that norm is the random gate initialization. The readout moves
> by about 4 and the gates by only about 0.6 over 50 s.
>
> **What it means.** Learning happens almost entirely in the readout layer. The gates act as a
> fixed random feature generator, which is why Approach C can impose its rank condition on the
> readout alone (§8.2).

#### 6.7.3 Digital twin on unseen inputs (seed 0)

| θ̂ frozen at | Test | MSE <i>x</i> | MSE <i>ẋ</i> | MSE θ | MSE θ̇ | one-step NMSE <i>ẍ</i> | one-step NMSE θ̈ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 20 s | step doublet | 1.11e-2 | 1.20e-2 | 7.58e-3 | 3.21e-2 | 0.62 | 0.43 |
| 20 s | chirp | 3.47e-1 | 5.92e-3 | 6.43e-3 | 3.25e-2 | 0.96 | 1.06 |
| 50 s | step doublet | 1.21e-2 | 7.36e-3 | 9.37e-3 | 6.55e-2 | 0.43 | 0.20 |
| 50 s | chirp | 1.50e-1 | 2.87e-3 | 1.46e-2 | 1.02e-1 | 1.13 | 0.73 |

For scale: the true θ − π in these tests stays within ±0.15 rad (variance about
6 × 10<sup>−3</sup> rad²). A θ MSE of 7 × 10<sup>−3</sup> is therefore no better than
predicting the equilibrium.

![Digital twin](figures/approach_a/digital_twin.png)

**Figure 6.** The frozen Lb-LSTM run as an open-loop simulator (digital twin) on two inputs it never
saw: a step doublet (top) and a chirp (bottom). Blue: weights frozen at 20 s. Orange: frozen at
50 s. Dashed: the true plant.

> **What it shows.** On the step doublet, the twin's pendulum starts swinging about a second
> before the input does, while the true pendulum is still at rest, and its cart overshoots to
> 0.5–0.6 m where the truth settles at 0.35 m. On the chirp, the true cart drifts to −0.37 m,
> but both twins drift the opposite way, and the twin pendulum's oscillations have the wrong
> phase and amplitude.
>
> **What it means.** The weights that observe so well online are not a model of the rig. The
> network learned the particular training trajectory, including its phase, rather than the
> physics. Freezing later (50 s) does not fix this.

**Robustness over initialization seeds 1–5**, reported as median [min, max]:

| Metric | Value |
|:---|:---|
| SS RMSE <i>ẋ</i> | 0.002 [0.002, 0.005] m/s |
| SS RMSE θ̇ | 0.019 [0.014, 0.022] rad/s |
| Twin one-step NMSE θ̈, frozen at 20 s: doublet / chirp | 1.27 [0.78, 3.15] / 1.07 [0.85, 3.36] |
| Twin one-step NMSE θ̈, frozen at 50 s: doublet / chirp | 1.56 [0.91, 5.79] / 0.99 [0.52, 2.40] |
| Twin free-run MSE θ, frozen at 20 s: doublet / chirp | 0.073 [0.014, 3.8] / 0.075 [0.025, 39] |

#### 6.7.4 Findings

1. **Observation works robustly.** Every seed beats the dirty derivative by more than an
   order of magnitude on θ̇, with a chatter ratio near 1.
2. **Identification from this experiment does not generalize.** The frozen model fits the
   training trajectory: frozen, teacher-forced θ̈ NMSE is 0.13 (frozen at 20 s)
   and 0.06 (frozen at 50 s) for seed 0, and 0.06–0.43 across seeds 1–5. On
   unseen inputs, the median one-step NMSE is about 1: no better than predicting zero. The
   seed-to-seed spread is large, which is the signature of non-identifiable weights.
3. **Why.**
   - The law $\dot{\hat\theta} = \Gamma\Phi^{\prime T}e$ drives <i>e</i> → 0, and it only needs
     Φ̂ = <i>g</i> *along the visited trajectory*.
   - The two-tone excitation confines the state to a thin manifold, which does not
     persistently excite the 1440-dimensional θ̂.
   - The recurrent inputs <i>ĥ</i> let the network fit the trajectory's *phase* as well as
     its state. The frozen model even predicts $\hat{\ddot\theta} = 0.48$ rad/s² at rest at
     the hanging equilibrium, where the truth is 0. That is why the twin moves before the
     doublet starts.
4. **Implication.** Approach A is a strong black-box *velocity observer*. It is not, from
   one run, a digital twin. Converging θ̂ needs either richer excitation or a
   parameter-error-driven term. Approach C's concurrent-learning history stack adds
   exactly that (§8). Approach B's physical structure shrinks the hypothesis class instead (§7).

---

## 7. Approach B: physics-informed PI-LSTM observer

Approach B is a Lyapunov-based **physics-informed** LSTM observer in the spirit of **Hart,
Griffis, Patil & Dixon [5]**. Approach A learns the whole acceleration field <i>g</i>(<i>x</i>, <i>u</i>) as a black
box. Approach B instead learns the four terms of the Euler–Lagrange equation,

$$M(q)\ddot q + V_m(q,\dot q)\dot q + G(q) + F(\dot q) = Bu,$$

with sub-networks whose **parametrization** enforces the mechanical invariants. The
invariants hold for *every* parameter value, so they hold throughout the adaptation
transient, not only at convergence:

| Invariant | How it is enforced | Holds for |
|:---|:---|:---|
| <i>M̂</i> = <i>M̂</i><sup><i>T</i></sup> ⪰ ε<sub><i>M</i></sub><i>I</i> | modified Cholesky <i>M̂</i> = <i>L</i><i>L</i><sup><i>T</i></sup> + ε<sub><i>M</i></sub><i>I</i>, softplus diagonal | all θ<sub><i>M</i></sub> |
| $z^T(\dot{\hat M} - 2\hat V_m)z = 0$ | <i>V̂</i><sub><i>m</i></sub> from Christoffel symbols of <i>M̂</i>, plus a skew gyroscopic term | all θ<sub><i>M</i></sub>, θ<sub><i>V</i></sub> |
| <i>Ĝ</i> conservative | $\hat G = \nabla_q \hat P$, gradient of a learned potential | all θ<sub><i>G</i></sub> |
| <i>q̇</i><sup><i>T</i></sup><i>F̂</i> ≥ 0 | <i>F̂</i> = diag(<i>d</i><sub><i>i</i></sub>)<i>q̇</i>, <i>d</i><sub><i>i</i></sub> = <i>d</i><sub><i>i</i></sub><sup>0</sup> softplus(·) &gt; 0 | all θ<sub><i>F</i></sub> |
| <i>M̂</i>, <i>P̂</i> independent of the cart position <i>x</i> | <i>x</i> is a cyclic coordinate of the learned Lagrangian | all θ |

Together these make the learned model **passive**: $\frac{d}{dt}(\hat T + \hat P) \le \dot q^TBu$.

![PI-LSTM structure](figures/diagrams/approach_b_pilstm_structure.svg)

**Diagram 6.** Structure of the PI-LSTM. Fixed harmonic features of the configuration feed the inertia
and potential blocks. The Coriolis force follows from the inertia by the Christoffel construction,
and a recurrent block learns a dissipative friction. The blocks are assembled into
Φ̂ = <i>M̂</i><sup>−1</sup>τ̂. The invariants in the green box hold for every parameter value.
Learning (dashed) uses only the measurable error <i>e</i>, through an adjoint Jacobian in the kinetic
metric (§7.5).

**Relation to Hart et al. [5].** [5] is a *tracking controller*. Its adaptation laws and its
sgn term use <i>r</i> = <i>ė</i> + α<i>e</i> with <i>e</i> = <i>q</i> − <i>q</i><sub><i>d</i></sub>, which is measurable under
full-state feedback. Carried into an observer, <i>r</i> contains the unmeasured velocity error, so B
adapts on the measurable error <i>e</i> = <i>q̃</i> + ν of §5, and its robustness rests on the
integral (RISE) argument of §5.5 instead. [5] also lists positive-definiteness of the learned
inertia as future work. Here it holds by construction for every parameter value (§7.2).

All updates are analytical ODEs in NumPy, with no autograd. The Jacobians of all four
parameter blocks match central finite differences to about 10<sup>−9</sup>.

- **What the structure buys.** It halves the steady-state velocity error of A. It recovers from
  the parameter step twice as fast. The frozen model is a usable, energy-consistent digital
  twin. It has 398 parameters instead of 1440.
- **What it does not buy.** It does not reduce the *initial* peaking (§7.8.5). Inertia
  identification is incomplete: <i>M̂</i> has 16 % relative error at 50 s, and <i>M̂</i><sub>22</sub>
  does not track the post-shift increase (§7.8.4).

### 7.1 Problem setting and Euler–Lagrange invariants

For the rig, the coordinates are $q = [x,\ \theta]^T$ and the input is <i>u</i> = <i>F</i> (with <i>n</i> = 2,
<i>m</i> = 1). Only <i>q</i> is measured, <i>y</i> = <i>q</i> + <i>v</i>, and <i>q̇</i> must be estimated. Approach B uses
**structural** knowledge only:

- the plant is an Euler–Lagrange system;
- the joint types: <i>x</i> is prismatic, θ is revolute;
- the input matrix $B = [1,\ 0]^T$: the force acts on the cart;
- the track is level, so <i>x</i> is cyclic;
- the order of magnitude of the inertia (§7.2.4).

It uses **no** parameter values: no <i>M</i>, <i>m</i>, <i>l</i>, <i>I</i>, <i>g</i>, <i>b</i> or <i>d</i>.

For a mechanical system with Lagrangian $\mathcal L = \tfrac12\dot q^TM(q)\dot q - P(q)$:

- **(P1)** $M(q) = M(q)^T \succ 0$. The kinetic energy $T = \tfrac12\dot q^TM\dot q$ is a
  positive-definite metric.
- **(P2)** With <i>V</i><sub><i>m</i></sub> built from the Christoffel symbols of <i>M</i>, the matrix <i>Ṁ</i> − 2<i>V</i><sub><i>m</i></sub>
  is skew-symmetric. So $\dot q^T(\tfrac12\dot M - V_m)\dot q = 0$: Coriolis and centripetal
  forces do no work.
- **(P3)** $G = \nabla_q P$ is conservative.
- **(P4)** Friction is dissipative: <i>q̇</i><sup><i>T</i></sup><i>F</i> ≥ 0.
- **(P5)** Power balance: <i>Ḣ</i> = <i>q̇</i><sup><i>T</i></sup>(<i>Bu</i> − <i>F</i>) ≤ <i>q̇</i><sup><i>T</i></sup><i>Bu</i> for <i>H</i> = <i>T</i> + <i>P</i>. The
  system is passive from <i>u</i> to <i>B</i><sup><i>T</i></sup><i>q̇</i>.

An unconstrained approximator of <i>q̈</i> satisfies none of these. Its implied inertia can
be indefinite, and its free response can create or destroy energy. §7.8.3 measures both
effects for Approach A.

### 7.2 Inertia sub-network: modified Cholesky parametrization

`src/observers/pilstm_network.py::cholesky_inertia`

$$\hat M(q) = L(q)L(q)^T + \epsilon_M I,\qquad L = D\tilde L,\qquad
\tilde L_{ii} = \mathrm{softplus}(a_{ii}),\quad \tilde L_{ij} = a_{ij}\ (i \gt j),\quad a = W_M^T\rho(q),$$

where $D = \mathrm{diag}(d_i) \succ 0$ is a fixed row scale (§7.2.4) and ρ(<i>q</i>) is the
feature layer (§7.2.3).

#### 7.2.1 Proofs

**Proposition 2 (symmetry and uniform positive-definiteness).** For every <i>W</i><sub><i>M</i></sub> and every
<i>q</i>: <i>M̂</i> = <i>M̂</i><sup><i>T</i></sup>, λ<sub>min</sub>(<i>M̂</i>) ≥ ε<sub><i>M</i></sub>, and
$\lVert\hat M^{-1}\rVert_2 \le 1/\epsilon_M$.

*Proof.* (<i>L</i><i>L</i><sup><i>T</i></sup>)<sup><i>T</i></sup> = <i>L</i><i>L</i><sup><i>T</i></sup>. For any <i>z</i>,
$z^T\hat Mz = \lVert L^Tz\rVert^2 + \epsilon_M\lVert z\rVert^2 \ge \epsilon_M\lVert z\rVert^2$.
Hence λ<sub>min</sub> ≥ ε<sub><i>M</i></sub> and $\lVert\hat M^{-1}\rVert_2 = 1/\lambda_{\min} \le 1/\epsilon_M$. ∎

The softplus diagonal makes <i>L</i> nonsingular ($\det L = \prod_i d_i\tilde L_{ii} \gt 0$), so
$LL^T \succ 0$ already. The ε<sub><i>M</i></sub><i>I</i> term adds a margin that is **uniform in the
parameters**: softplus can approach 0, so λ<sub>min</sub>(<i>L</i><i>L</i><sup><i>T</i></sup>) alone has no parameter-free
lower bound. Consequently, Φ̂ = <i>M̂</i><sup>−1</sup>τ̂ is always well defined, and no
adaptation transient can produce a singular inertia.

**Proposition 3 (no loss of generality).** The map $L \mapsto LL^T + \epsilon_MI$, over
lower-triangular <i>L</i> with positive diagonal, is a bijection onto
$\lbrace M = M^T : M - \epsilon_MI \succ 0\rbrace$.

*Proof.* Every symmetric positive-definite matrix <i>M</i> − ε<sub><i>M</i></sub><i>I</i> has a unique Cholesky
factor with positive diagonal. Softplus maps $\mathbb R$ onto (0, ∞), so every such
factor is reached. ∎

So the constraint excludes only physically impossible inertias (and those lighter than
ε<sub><i>M</i></sub>). ε<sub><i>M</i></sub> = 0.05, while the rig's true λ<sub>min</sub>(<i>M</i>) ≈ 0.126.

**Proposition 4 (upper bound).** With the harmonic features of §7.2.3, $\lVert\rho\rVert^2 = 1 + K$
for one revolute joint. So $\lvert a_r\rvert \le \lVert W_M\rVert\sqrt{1+K} \le \bar W_M\sqrt{1+K}$
under the projection of §7.5, and <i>M̂</i> is bounded above by an explicit
<i>M̄</i>(<i>W̄</i><sub><i>M</i></sub>, <i>D</i>). The adapted inertia therefore lives in the compact set
ε<sub><i>M</i></sub><i>I</i> ⪯ <i>M̂</i> ⪯ <i>M̄I</i>.

#### 7.2.2 Configuration derivatives

The Christoffel symbols and the adaptation law both need $\partial\hat M/\partial q_k$:

$$\frac{\partial L_r}{\partial q_k} = g_r^{\prime}(a_r)\thinspace W_{M,r}^T\frac{\partial\rho}{\partial q_k},\qquad
\frac{\partial\hat M}{\partial q_k} = \frac{\partial L}{\partial q_k}L^T + L\frac{\partial L}{\partial q_k}^T,$$

with <i>g</i><sub><i>r</i></sub> = <i>d</i><sub><i>i</i></sub> softplus on the diagonal and <i>g</i><sub><i>r</i></sub> = <i>d</i><sub><i>i</i></sub> · id below
it. `tests/test_pilstm.py` checks $\partial\hat M/\partial q$ against finite differences.

#### 7.2.3 Feature layer

$$\rho(q) = \big[\thinspace 1,\ \xi(q),\ \tanh(V_0^T\xi(q) + b_0)\thinspace \big],\qquad
\xi(q) = \big[\cos k\theta,\ \sin k\theta\big]_{k=1..K}\ \ (\text{revolute}),\quad s(x - \mu)\ \ (\text{prismatic}).$$

The first layer is fixed; only the output layers <i>W</i><sub><i>M</i></sub>, <i>W</i><sub><i>V</i></sub> and <i>w</i><sub><i>G</i></sub> adapt. This keeps
$\partial^2\hat M/\partial q\thinspace \partial\theta_M$, which the Christoffel Jacobian needs
(§7.5), in closed form.

- **Default:** <i>K</i> = 2 harmonics and no random tanh units. For the rig this gives 5 features.
- **Why harmonics.** They are orthogonal over a revolution, so the adaptation is well
  conditioned.
- **Measured alternative.** A random tanh layer (24 units, <i>K</i> = 1) makes the gravity block
  adapt 2–3× more slowly and worsens the post-shift θ̇ error 2.3× (§7.8.6).
- **Capacity.** `n_features > 0` adds random tanh capacity for mechanisms outside the
  harmonic span.

#### 7.2.4 Dimensionless row scale and the inertia prior

On the simulated rig, <i>M</i><sub>11</sub> ≈ 2.6 kg and <i>M</i><sub>22</sub> ≈ 0.13 kg·m², a 20× spread. On the
recorded rig <i>M</i><sub>22</sub> is about 0.03–0.05 kg·m² (§12.5.4), so the spread is 55–90×. With
<i>D</i> = <i>I</i>, a single adaptation gain γ<sub><i>M</i></sub> is simultaneously too slow for the cart row
and too fast for the pendulum row.

Setting $D = \mathrm{diag}(\sqrt{m^0_i})$, where <i>m</i><sup>0</sup> is the inertia prior, makes <i>W</i><sub><i>M</i></sub>
dimensionless. <i>DL</i> is still lower-triangular with a positive diagonal, so Propositions
2–4 are unchanged. The row scale folds into <i>g</i>′ and <i>g</i>′′, so the Jacobian engine is
unchanged too.

The initial parameters give <i>M̂</i>(<i>q</i>; θ(0)) = diag(<i>m</i><sup>0</sup>) for all <i>q</i>. The
default <i>m</i><sup>0</sup> = (2.0, 0.2) is an order-of-magnitude, datasheet-level prior. It is 24 % and
55 % off the true pre-shift values, and 27 % and 3 % off the post-shift values. §7.8.6
reports <i>m</i><sup>0</sup> = (1, 0.1) and (5, 0.5) as well. Approaches D and E start from the same prior.

#### 7.2.5 Cyclic coordinates

On a level track, <i>x</i> does not appear in $\mathcal L$. The configuration features therefore
embed only the non-cyclic coordinates, so <i>M̂</i>, <i>P̂</i> and <i>S</i> are invariant to <i>x</i>
**by construction**, and $\hat G_x \equiv 0$. By Noether's theorem, the learned model then
conserves the cart momentum (<i>M̂q̇</i>)<sub>1</sub> whenever <i>u</i> = 0 and <i>F̂</i> = 0.

In the final configuration this prior makes little numerical difference (§7.8.6). With random
features and <i>D</i> = <i>I</i>, however, an <i>x</i>-dependent inertia produces spurious Christoffel forces that
destabilize adaptation, so the prior is kept. The same symmetry, imposed on the black boxes, is
improvement 2 of the shared benchmark (§11.5).

### 7.3 Coriolis, gravity and friction sub-networks

#### 7.3.1 Skew-symmetry by construction (Christoffel symbols)

$$\hat C_{ij}(q,\dot q) = \sum_k \Gamma_{ijk}\dot q_k,\qquad
\Gamma_{ijk} = \tfrac12\left(\frac{\partial\hat M_{ij}}{\partial q_k} + \frac{\partial\hat M_{ik}}{\partial q_j} - \frac{\partial\hat M_{jk}}{\partial q_i}\right).$$

**Proposition 5.** For every θ<sub><i>M</i></sub>, $N := \dot{\hat M} - 2\hat C$ is skew-symmetric.

*Proof.* With $`\dot{\hat M}_{ij} = \sum_k \partial_k\hat M_{ij}\thinspace \dot q_k`$:

$$N_{ij} = \sum_k\left(\partial_k\hat M_{ij} - \partial_k\hat M_{ij} - \partial_j\hat M_{ik} + \partial_i\hat M_{jk}\right)\dot q_k
= \sum_k\left(\partial_i\hat M_{jk} - \partial_j\hat M_{ik}\right)\dot q_k.$$

Swapping $i \leftrightarrow j$ flips the sign, so <i>N</i><sup><i>T</i></sup> = −<i>N</i>. The proof uses only symmetry
and differentiability of <i>M̂</i>, and Proposition 2 guarantees both for every parameter
value. ∎

- **Implementation.** The code evaluates the equivalent vector form
  $\hat C\dot q = \dot{\hat M}\dot q - \tfrac12\nabla_q(\dot q^T\hat M\dot q)$.
- **Check against the true rig.** For the true <i>M</i>(θ) this reproduces the rig's Coriolis
  matrix, whose only non-zero entry is <i>C</i><sub>12</sub> = −<i>ml</i>θ̇ sin θ.
- **Tests.** The tests check the matrix against a brute-force Christoffel sum over
  finite-difference derivatives, and check <i>z</i><sup><i>T</i></sup><i>Nz</i> = 0 for random parameters.
- **Measured along the trajectory.** $\max\lvert z^TNz\rvert/\lVert z\rVert^2 = 7\times10^{-17}$.

**Gyroscopic block θ<sub><i>V</i></sub>.** The Christoffel term is fully determined by θ<sub><i>M</i></sub>.
The separate block θ<sub><i>V</i></sub> parametrizes

$$S(q,\dot q) = \sum_{i \lt j} s_{ij}\thinspace (E_{ij} - E_{ji}),\qquad s_{ij} = W_{V,ij}^T\big(\rho(q)\otimes\dot q\big),$$

and <i>V̂</i><sub><i>m</i></sub> = <i>Ĉ</i> + <i>S</i>. <i>S</i> is skew, so $\dot{\hat M} - 2\hat V_m = N - 2S$ remains
skew-symmetric, and <i>q̇</i><sup><i>T</i></sup><i>Sq̇</i> = 0: the extra force does no work. It is quadratic
in <i>q̇</i>, like a real Coriolis force. It can represent power-neutral forces outside the
Christoffel family, such as gyroscopic coupling. The rig has none, and θ<sub><i>V</i></sub> indeed
stays near 0: its drift from initialization is below 0.01 (Figure 12).

#### 7.3.2 Conservative gravity

$$\hat P(q) = w_G^T\rho(q),\qquad \hat G(q) = \nabla_q\hat P = D\rho(q)^Tw_G.$$

<i>Ĝ</i> is a gradient, so it is curl-free for every <i>w</i><sub><i>G</i></sub>, and it is linear in <i>w</i><sub><i>G</i></sub>. On
the rig's true potential <i>P</i> = <i>mgl</i> cos θ, the idealized test (true <i>M</i>, 1° noise)
converges to <i>w</i><sub><i>G</i>,cosθ</sub> = 0.808 against the true <i>mgl</i> = 0.812.

#### 7.3.3 Dissipative recurrent friction

A continuous-time LSTM with the same cell as Approach A (§6.1) runs on
$\zeta_F = [s\odot\dot q,\ \hat h_F,\ 1]$. Its readout φ<sub><i>F</i></sub> = <i>W</i><sub><i>h</i></sub><sup><i>T</i></sup><i>h</i> sets a diagonal,
velocity- and history-dependent damping:

$$\hat F = \mathrm{diag}(d)\thinspace \dot q,\qquad d_i = d^0_i\thinspace \mathrm{softplus}(\phi_{F,i} - 3) \gt 0
\ \ \Rightarrow\ \ \dot q^T\hat F = \textstyle\sum_i d_i\dot q_i^2 \ge 0.$$

Viscous, Coulomb and Stribeck laws all have this form, with
<i>d</i><sub><i>i</i></sub>(<i>v</i>) = <i>F</i><sub><i>i</i></sub>(<i>v</i>)/<i>v</i> ≥ 0. The LSTM memory lets <i>d</i><sub><i>i</i></sub> depend on the velocity history, so it
can capture dynamic friction and belt hysteresis *to the extent that these are dissipative*.

- **The price.** Pre-sliding hysteresis that temporarily returns energy (as in LuGre bristle
  dynamics) cannot be represented.
- **Unconstrained option.** `dissipative_friction=False` gives <i>F̂</i> = φ<sub><i>F</i></sub>. Its
  learned friction injected power in **58 %** of samples (§7.8.6). The dissipative form gives
  0 %.

#### 7.3.4 Power balance of the learned model

**Proposition 6.** Along the learned dynamics
<i>M̂q̈</i> + <i>V̂</i><sub><i>m</i></sub><i>q̇</i> + <i>Ĝ</i> + <i>F̂</i> = <i>Bu</i>, the learned energy
$\hat H = \tfrac12\dot q^T\hat M\dot q + \hat P$ satisfies
$\dot{\hat H} = \dot q^TBu - \dot q^T\hat F \le \dot q^TBu$, for every θ.

*Proof.*

$$\dot{\hat H} = \dot q^T\hat M\ddot q + \tfrac12\dot q^T\dot{\hat M}\dot q + \nabla\hat P^T\dot q
= \dot q^T(Bu - \hat V_m\dot q - \hat G - \hat F) + \tfrac12\dot q^T\dot{\hat M}\dot q + \hat G^T\dot q
= \dot q^T(Bu - \hat F) + \tfrac12\dot q^T(\dot{\hat M} - 2\hat V_m)\dot q.$$

The last term vanishes by Proposition 5, and <i>q̇</i><sup><i>T</i></sup><i>F̂</i> ≥ 0 by §7.3.3. ∎

- **Consequence.** The frozen PI-LSTM is passive. With <i>u</i> = 0 it can never gain energy,
  and with <i>u</i> = 0, <i>F̂</i> = 0 it conserves <i>Ĥ</i> exactly.
- **Numerical check.** On the adapted model (RK4, 1 ms, 10 s free swing),
  $\max\lvert\hat H(t) - \hat H(0)\rvert = 7.5\times10^{-14}$ J (§7.8.3).

### 7.4 Observer

`src/observers/pilstm_observer.py`. The observer is the skeleton of §5 with the black box
replaced by the structured model:

![Observer block diagram, Approach B](figures/diagrams/approach_b_observer_block_diagram.svg)

**Diagram 7.** Block diagram of the PI-LSTM observer. The filter, the feedback χ and the robust
term are those of §5. Only the model block (Diagram 6) and the blockwise adaptation law differ.

$$\dot{\hat q} = \hat{\dot q},\qquad
\dot{\hat{\dot q}} = \hat\Phi + k_s\thinspace \mathrm{sgn}(e) + \chi,\qquad
\hat\Phi = \hat M^{-1}(\hat q)\big[Bu - \hat V_m(\hat q,\hat{\dot q})\hat{\dot q} - \hat G(\hat q) - \hat F\big].$$

The auxiliary filter (<i>p</i>, ν, η, <i>e</i>) and χ are exactly those of §5.2 with
<i>x̃</i><sub>1</sub> = <i>q̃</i>. With $r = \tilde{\dot q} + \alpha\tilde q + \eta$ and <i>V</i><sub>0</sub> of §5.3,

$$\dot V_0 = -\alpha(\lVert\tilde q\rVert^2 + \lVert\eta\rVert^2 + \lVert\nu\rVert^2) - k_r\lVert r\rVert^2 + r^T\big(\ddot q - \hat\Phi - k_s\thinspace \mathrm{sgn}(e)\big).$$

**Stability sketch.** Let <i>N</i> = <i>q̈</i> − Φ̂. As in §5.5, if θ̂ stays in a compact
set (guaranteed by projection, §7.5) and <i>N</i>, <i>Ṅ</i> are bounded along the trajectory, the RISE
integral lemma gives asymptotic convergence when <i>k</i><sub><i>s</i></sub> exceeds its bound,
$\max\lbrace \zeta_1+\zeta_2,\ \zeta_1+\zeta_3/\alpha\rbrace$. With the kinetic metric of §7.5 the adaptation
cancels α<i>e</i><sup><i>T</i></sup><i>M̂</i>Φ′θ̃ rather than α<i>e</i><sup><i>T</i></sup>Φ′θ̃. The difference,
α<i>e</i><sup><i>T</i></sup>(<i>I</i> − <i>M̂</i>)Φ′θ̃, is bounded and adds its bound to the second entry of that
maximum. Otherwise it gives uniform ultimate boundedness. The default <i>k</i><sub><i>s</i></sub> = 0.2 is below the
bound, so the experiments run in the UUB regime, as in A.

The structure changes the bound on Φ̂ in two opposite ways:

- **Tighter.** By Propositions 2 and 4, $\lVert\hat M^{-1}\rVert \le 1/\epsilon_M$, and
  <i>Ĝ</i> and <i>F̂</i> are bounded on compact sets, uniformly over the projection balls.
  Every learned term has a physical interpretation and a certified bound.
- **Looser.** The Christoffel term is **quadratic** in $\hat{\dot q}$:
  $\lVert\hat C\hat{\dot q}\rVert \le k_C\lVert\hat{\dot q}\rVert^2$. Approach A's
  Φ̂ = <i>W</i><sub><i>h</i></sub><sup><i>T</i></sup><i>h</i> is instead globally bounded, because $\lVert h\rVert_\infty \le 1$.
  The PI-LSTM's boundedness argument is therefore **semi-global**, not global: a large
  velocity-estimate transient can feed itself through the learned Coriolis term. The true
  plant has the same quadratic term, so this is the price of representing it faithfully.
  §7.7 shows this failure mode with the Euclidean-metric gradient.

### 7.5 Jacobian engine and blockwise adaptation

`src/adaptation/pilstm_jacobian_engine.py`

θ = [θ<sub><i>M</i></sub>, θ<sub><i>V</i></sub>, θ<sub><i>G</i></sub>, θ<sub><i>F</i></sub>] has 398 parameters on the rig: 15, 20,
5 and 358. Every block adapts simultaneously:

$$\dot{\hat\theta}_\beta = \mathrm{proj}_\beta\big(\Gamma_\beta\thinspace \Phi_\beta^{\prime T} W e\big),\qquad \lVert\hat\theta_\beta\rVert \le \bar W_\beta,\qquad \beta \in \lbrace M, V, G, F\rbrace ,$$

with the smooth projection of §6.3 applied per block.

**Adjoint form.** Φ̂ = <i>M̂</i><sup>−1</sup>τ̂, so
$`\Phi^{\prime}_\beta = \hat M^{-1}(\partial\hat\tau/\partial\theta_\beta - (\partial\hat M/\partial\theta_\beta)\hat\Phi)`$.
With the adjoint vector λ = <i>M̂</i><sup>−1</sup><i>We</i>:

$$\Phi_\beta^{\prime T}We = \frac{\partial}{\partial\theta_\beta}\Big[\lambda^T\hat\tau - \lambda^T\hat M\hat\Phi\Big]_{\lambda,\hat\Phi\ \text{held}}.$$

This is evaluated in <i>O</i>(<i>p</i>) without forming Φ′:

| Block | Φ<sub>β</sub><sup>′<i>T</i></sup><i>We</i> |
|:---|:---|
| <i>G</i> | −<i>D</i>ρ λ |
| <i>V</i> (pair <i>ij</i>) | −(λ<sub><i>i</i></sub><i>q̇</i><sub><i>j</i></sub> − λ<sub><i>j</i></sub><i>q̇</i><sub><i>i</i></sub>) (ρ ⊗ <i>q̇</i>) |
| <i>F</i> | $\Phi_F^{\prime T}(-\lambda\odot\partial\hat F/\partial\phi_F)$, via the Kronecker product form of §6.2 |
| $`M`$ (entry $`r`$) | $`-(Z + K)_r\thinspace g_r^{\prime}\rho - \sum_k Y_{k,r}\big(g_r^{\prime\prime}\thinspace \beta_{rk}\thinspace \rho + g_r^{\prime}\thinspace \partial_k\rho\big)`$ |

The inertia block is the only nontrivial one. <i>M̂</i> enters both through <i>M̂</i><sup>−1</sup>
and through the Christoffel vector
$\lambda^T\hat C\dot q = \sum_k a_k^T\thinspace \partial_k\hat M\thinspace \dot q$, with
$a_k = \dot q_k\lambda - \tfrac12\lambda_k\dot q$. That gives

$$K = (\lambda\hat\Phi^T + \hat\Phi\lambda^T)L,\qquad
Z = \sum_k(\dot q\thinspace a_k^T + a_k\dot q^T)\thinspace \partial_kL,\qquad
Y_k = a_k\dot q^TL + \dot q\thinspace a_k^TL,$$

with $\beta_{rk} = W_{M,r}^T\partial_k\rho$. The second-order term
$\partial(\partial_kL_r)/\partial W_r = g_r^{\prime\prime}\beta_{rk}\rho + g_r^{\prime}\partial_k\rho$ is why the
feature layer is kept fixed.

`tests/test_pilstm.py` checks all four blocks against central finite differences (for both
friction forms, and with the optional rig-force block X of §12.5.4), and checks the fast product against the explicit Φ<sup>′<i>T</i></sup><i>We</i>.

**Error metric <i>W</i>** (`metric=`):

| `metric` | <i>W</i> | λ | Gradient of |
|:---|:---|:---|:---|
| `"euclidean"` | <i>I</i> | <i>M̂</i><sup>−1</sup><i>e</i> | $\tfrac12\lVert e\rVert^2$ |
| `"kinetic"` (default) | <i>M̂</i> | <i>e</i> | $\tfrac12 e^T\hat Me$, the kinetic-energy metric |

Both are descent directions, since Φ<sup>′<i>T</i></sup><i>W</i>Φ′ ⪰ 0, and both keep θ̂
in the projection balls. They differ in loop gain. The Euclidean law's effective gain
scales as <i>M̂</i><sup>−2</sup>: that is <i>M̂</i><sub>22</sub><sup>−2</sup> ≈ 60 for the light pendulum
coordinate, against <i>M̂</i><sub>11</sub><sup>−2</sup> ≈ 0.14 for the cart, a ratio of about 400. It also
grows further whenever adaptation shrinks <i>M̂</i>. The kinetic metric removes one factor of
<i>M̂</i><sup>−1</sup> and, together with the dimensionless row scale of §7.2.4, balances the two
channels. Measured: the Euclidean law diverges at <i>t</i> = 3.6 s on the benchmark (§7.8.6). D and E
reuse the kinetic metric for their instantaneous laws.

### 7.6 Discretization

As in §6.4: measurements and inputs are held zero-order between 1 kHz samples, and all
observer states are integrated with forward Euler (<i>n</i><sub><i>s</i></sub> = 1 sub-step). After each step a radial
rescale per block keeps the discrete flow inside <i>W̄</i><sub>β</sub> (a safeguard; in the reported
runs every block stays below 48 % of its radius). The frozen-model rollouts in §7.8.3 use RK4.

### 7.7 Design decisions

Each choice below was tested against its alternative. The last column gives the measured effect.

| Choice | Alternative | Measured effect of the alternative |
|:---|:---|:---|
| Kinetic-energy metric (§7.5) | Euclidean gradient | Diverges at 3.6 s (§7.8.6). The adjoint λ = <i>M̂</i><sup>−1</sup><i>e</i> amplifies the light pendulum channel about 100× |
| Harmonic features (§7.2.3) | 24 random tanh features | Slower gravity learning; post-shift θ̇ error 2.3× worse (§7.8.6) |
| Dimensionless Cholesky row scale (§7.2.4) | <i>D</i> = <i>I</i> | One gain cannot suit the 20× inertia spread. Combined with random features, the quadratic Christoffel term drove <i>M̂</i><sub>12</sub> from −0.15 to −0.70 within 250 ms (the semi-global effect of §7.4) |
| Cyclic cart coordinate (§7.2.5) | <i>x</i> among the features | Little effect in the final configuration (§7.8.6). With random features and <i>D</i> = <i>I</i>, the <i>x</i>-features of <i>P̂</i> absorbed the <i>u</i>-correlated cart error and gravity was not learned ($\lVert w_G\rVert \approx 0.3$, against <i>mgl</i> = 0.81) |
| Dissipative friction (§7.3.3) | Unconstrained <i>F̂</i> = <i>W</i><sub><i>h</i></sub><sup><i>T</i></sup><i>h</i> | Learned friction injects power in 58 % of samples |

With all five choices in place, the observer is stable for every prior and seed tried.

The Approach A baseline was re-tuned on this scenario too: input scales, γ<sub><i>h</i></sub>,
γ<sub><i>g</i></sub> and <i>L</i>. Its defaults, with the same data-driven normalization, were within noise of
its best, so they are used unchanged.

### 7.8 Results

#### 7.8.1 Scenario

`python experiments/run_pilstm_validation.py --seeds 5 --ablations` (about 2.5 min). This is
scenario S2 of the shared benchmark (§11.1).

- **Large deflection.** θ(0) = 0.5 rad from **upright**, in the plant's convention.
  The pendulum falls and swings almost full circle: θ ∈ [0.5, 5.8] rad and
  $\lvert\dot\theta\rvert$ up to 5 rad/s. This exercises <i>M̂</i>(θ) and <i>P̂</i>(θ)
  over their whole domain.
- **Noise.** U(±1.0°) encoder noise on θ, twice the testbed default, plus ±0.2 mm
  cart noise and 4096-count quantization.
- **Sudden parameter shift.** At <i>t</i> = 25 s the pendulum becomes 50 % heavier: <i>m</i> and <i>I</i>
  are both scaled by 1.5 (same geometry, denser rod; `--mass-only` keeps <i>I</i>). The true
  <i>M</i><sub>22</sub> jumps from 0.129 to 0.193, the amplitude of <i>M</i><sub>12</sub> from 0.083 to 0.124, and
  <i>mgl</i> from 0.81 to 1.22.
- **Excitation.** Open-loop <i>u</i> = 2 sin 3<i>t</i> + 1.2 cos 6<i>t</i>. The cart starts at the
  drift-cancelling velocity −2/(3(<i>M</i> + <i>m</i>)). A's 1.5 rad/s excitation drives the
  cart into the ±0.5 m bumpers once the mass step breaks the momentum balance. With this
  excitation the cart stays within ±0.16 m.
- **Observer inputs.** Encoder data and the *commanded* force. Both LSTMs are normalized
  from the first 5 s of encoder data.

#### 7.8.2 Velocity reconstruction (noise seed 42)

| RMSE / peak | PI-LSTM | Lb-LSTM (A) | Dirty derivative |
|:---|---:|---:|---:|
| <i>ẋ</i>, transient 0–5 s [m/s] | 0.0348 | 0.0469 | **0.0198** |
| θ̇, transient 0–5 s [rad/s] | **0.147** | 0.158 | 0.502 |
| <i>ẋ</i>, pre-shift 15–25 s | **0.0026** | 0.0147 | 0.0161 |
| θ̇, pre-shift 15–25 s | **0.0265** | 0.0590 | 0.502 |
| <i>ẋ</i>, post-shift 25–30 s | **0.0038** | 0.0103 | 0.0131 |
| θ̇, post-shift 25–30 s | **0.0244** | 0.0375 | 0.496 |
| <i>ẋ</i>, steady 35–50 s | **0.0026** | 0.0057 | 0.0149 |
| θ̇, steady 35–50 s | **0.0225** | 0.0340 | 0.496 |
| peak $\lvert\dot\theta\text{ err}\rvert$, 0–2 s | 0.470 | **0.441** | 1.14 |
| peak $\lvert\dot\theta\text{ err}\rvert$, 25–27 s | **0.047** | 0.106 | 1.17 |
| chatter ratio θ̇ (steady) | **1.06** | 1.07 | 140 |

Online model fit (35–50 s), as NMSE of Φ̂ against the true acceleration:

| | PI-LSTM | Lb-LSTM (A) |
|:---|---:|---:|
| <i>ẍ</i> | 0.044 | 0.095 |
| θ̈ | 0.0011 | 0.0052 |

![Velocity tracking](figures/approach_b/velocity_tracking.png)

**Figure 7.** Estimated against true velocities on the swing-through scenario, in three windows: the
first 3 s after release, around the mass step at 25 s, and the last 4 s. Top: cart. Bottom:
pendulum.

> **What it shows.** In the first second both learned observers miss the cart velocity, A (red)
> by more than B (blue): A overshoots to 0.52 m/s and −0.38 m/s where the truth peaks at 0.44
> and −0.30. Around the mass step and in steady state, both lie on the dashed truth, while the
> dirty derivative (green) is a ±0.7 rad/s noise band around the pendulum velocity.
>
> **What it means.** Once settled, both observers give clean velocities. The structured model
> makes smaller errors while it is still learning, especially on the cart.

![Error norm](figures/approach_b/error_norm.png)

**Figure 8.** Size of the velocity-estimation error (200 ms RMS, log scale) over the whole 50 s
swing-through run.

> **What it shows.** Both learned observers start near 0.2–0.4 and fall below 0.1 within a few
> seconds. From about 10 s on, B (blue) sits mostly below A (red), and nothing happens to B's
> error at the mass step (dotted line). The dirty derivative stays flat near 0.5.
>
> **What it means.** The physics structure roughly halves the steady-state error, and a sudden
> 50 % change of the pendulum causes no error burst.

**Robustness over seeds 1–5**, where the seed sets the noise realization and both
observers' initialization. Values are median [min, max]; neither observer diverged in any
run.

| Metric | PI-LSTM | Lb-LSTM (A) |
|:---|:---|:---|
| <i>ẋ</i> RMSE, steady | **0.0025** [0.0025, 0.0026] | 0.0061 [0.0041, 0.0092] |
| θ̇ RMSE, steady | **0.020** [0.020, 0.022] | 0.041 [0.032, 0.043] |
| θ̇ RMSE, post-shift 25–30 s | **0.020** [0.018, 0.023] | 0.047 [0.042, 0.069] |
| peak $\lvert\dot\theta\text{ err}\rvert$, 0–2 s | 0.46 [0.44, 0.47] | **0.43** [0.40, 0.45] |
| samples with (<i>M̂</i><sup>−1</sup>)<sub>11</sub> ≤ 0 | **0 %** [0, 0] | 1.6 % [0.7, 7.0] |

The PI-LSTM's seed-to-seed spread is 5–50× smaller than Approach A's.

#### 7.8.3 Physical plausibility and energy

| Along the 50 s trajectory | PI-LSTM | Lb-LSTM (A) |
|:---|---:|---:|
| min<sub><i>t</i></sub> λ<sub>min</sub>(<i>M̂</i>(<i>q̂</i>)) (floor ε<sub><i>M</i></sub> = 0.05) | 0.115 | n/a (no <i>M̂</i>) |
| min<sub><i>t</i></sub> <i>T̂</i> | 0 (at $\hat{\dot q} = 0$) | n/a |
| $\max\lvert z^T(\dot{\hat M} - 2\hat V_m)z\rvert/\lVert z\rVert^2$ | 7 × 10<sup>−17</sup> | n/a |
| friction injects power | 0 % of samples | n/a |
| implied input gain $\partial\hat\Phi_x/\partial u \le 0$ | **0 %** | **5.7 %** |
| median $\lVert\partial\hat\Phi/\partial u - M^{-1}B\rVert / \lVert M^{-1}B\rVert$ (steady) | 0.19 | 0.88 |

**Why the input gain is the right comparison.** The black box has no inertia matrix, but
for any Euler–Lagrange plant, $\partial\ddot q/\partial u = M^{-1}B$. Its first entry
(<i>M</i><sup>−1</sup>)<sub>11</sub> &gt; 0 because the inverse of a positive-definite matrix has a positive
diagonal. A black box that predicts $\partial\hat\Phi_x/\partial u \le 0$ is predicting
that pushing the cart forward accelerates it backward: a negative effective mass.
Approach A does this in 5.7 % of samples, and its implied gain is off by 88 % even in
steady state. The PI-LSTM's is off by 19 %, and positive by construction.

![Inertia learning](figures/approach_b/inertia_learning.png)

**Figure 9.** The inertia matrix the PI-LSTM learns, entry by entry, against the truth (dashed), and
(bottom right) the cart's input gain implied by each model. The dotted line marks the mass step.

> **What it shows.** <i>M̂</i><sub>11</sub> (cart plus pendulum mass) climbs slowly from the prior 2.0 to
> 2.3 kg but never reaches the true 2.63–2.75 kg. <i>M̂</i><sub>12</sub> oscillates with the right shape
> and sign, at about 60 % of the true amplitude after the step. <i>M̂</i><sub>22</sub> oscillates with
> the swing where the truth is constant, and does not follow the jump from 0.129 to 0.193. In
> the last panel, B's input gain stays positive near 0.45 (truth 0.38). A's hovers at 0–0.2 and
> dips below zero early in the run.
>
> **What it means.** B's inertia is always physically valid, but it is not accurately
> identified: the velocity estimate only needs the right *ratio* of inertia to gravity, and the
> open-loop data do not pin down the absolute scale. A's implied input gain is far off and, at
> times, physically impossible: a negative mass.

![Physical invariants](figures/approach_b/physical_invariants.png)

**Figure 10.** Left: the smallest eigenvalue of the learned inertia, against the structural floor
ε<sub><i>M</i></sub> = 0.05 and the true value. Right: the learned kinetic energy against the true one.

> **What it shows.** The learned inertia's smallest eigenvalue stays between 0.115 and 0.23, far
> above the floor, for the whole run. The learned kinetic energy is never negative and follows
> the true energy's peaks, slightly lower after the mass step.
>
> **What it means.** The mechanical laws built into B hold at every instant of learning, not
> just at the end. That is the guarantee of Propositions 2 and 6, observed in practice.

**Frozen models on an unseen free swing.** Weights are frozen at 50 s. Each model is
released from rest at θ = π − 1 with <i>u</i> = 0 for 10 s and compared with the true
post-shift rigid body (friction removed).

| Frozen model | θ RMSE | True energy along the response |
|:---|---:|:---|
| PI-LSTM | **0.070 rad** | stays within 0.01 J of the truth |
| Lb-LSTM (A) | 0.613 rad | **loses up to 0.55 J of the 0.56 J swing** |

The black box encodes a spurious, configuration-dependent dissipation. The PI-LSTM's own
energy <i>Ĥ</i> is conserved to 7.5 × 10<sup>−14</sup> J, as Proposition 6 requires.

![Free swing](figures/approach_b/free_swing_energy.png)

**Figure 11.** Left: the frozen models released from rest with no input, against the true rigid
pendulum. Right: the true mechanical energy along each model's response.

> **What it shows.** The frozen PI-LSTM (blue) swings almost on top of the truth for all 10 s.
> The frozen Lb-LSTM (orange) swings with too small an amplitude, about a shifted centre, at the
> wrong frequency. Its trajectory loses up to 0.55 J of the 0.56 J the swing carries, while B's
> energy stays flat.
>
> **What it means.** B's frozen model is a usable simulator of the rig. A's frozen model would
> predict that the pendulum almost stops by itself, which the real, nearly frictionless pendulum
> never does.

#### 7.8.4 Resilience to the parameter shift

**Velocity estimation.** After the +50 % mass step, the PI-LSTM's θ̇ error peaks
at 0.047 rad/s, versus 0.106 for A. Its 25–30 s RMSE (0.024) is already at its
steady-state level. There is no transient peaking, because nothing in the structured
model can jump: <i>M̂</i> is bounded, <i>Ĝ</i> is bounded, and the adaptation of each block
is rate-limited by its projection. See Figure 12, where no block's drift steps at 25 s.

**Identification is only partial:**

- **<i>M̂</i><sub>11</sub> (cart + pendulum mass).** It rises steadily, 2.0 → 2.30 kg over 50 s,
  but is still 16 % below the true 2.745 kg at the end. Cart-mass learning is slow at
  γ<sub><i>M</i></sub> = 5; γ<sub><i>M</i></sub> ≥ 30 diverges.
- **<i>M̂</i><sub>22</sub> does not track the step (0.129 → 0.193).** The θ channel constrains the
  ratio <i>P̂</i>/<i>M̂</i><sub>22</sub> well: θ̈ NMSE is 0.001. The absolute scale of
  <i>M</i><sub>22</sub> is visible only through the weak <i>M</i><sub>12</sub> coupling to <i>ẍ</i>. This is an
  identifiability limit of the open-loop excitation, not of the parametrization: with the
  true pre-shift inertia as prior, <i>M̂</i> error falls to 4 % (§7.8.6). The learned
  <i>M̂</i><sub>22</sub> also varies spuriously with θ: by up to ±0.05 early on and ±0.015
  at the end, where the truth is constant.
- **<i>M̂</i><sub>12</sub>(θ).** It has the right shape and sign (∝ cos θ), with
  about 60 % of the post-shift amplitude.

![Block adaptation](figures/approach_b/block_adaptation.png)

**Figure 12.** How far each parameter block has moved from its initial value (log scale): inertia M,
gyroscopic V, gravity G and friction F.

> **What it shows.** Gravity (dashed) and inertia (solid) move the most, to about 1 and 0.4,
> mostly in the first 10 s. Friction moves about 0.015 and the gyroscopic block less than 0.01.
> No curve jumps at the mass step. Every block stays below 48 % of its projection radius.
>
> **What it means.** The learning goes where the physics is: gravity and inertia dominate the
> pendulum's motion. The gyroscopic block correctly stays near zero, because the rig has no
> gyroscopic forces, and friction barely moves because the simulated friction is tiny. The
> projection bounds are never reached.

#### 7.8.5 Initial peaking

The PI-LSTM does **not** reduce the peak velocity error in the first 2 s: 0.47 rad/s versus
0.44 rad/s, and this holds for every seed. At <i>t</i> = 0, <i>M̂</i>, <i>P̂</i> and <i>F̂</i> are
still the uninformed prior. Gravity, the dominant θ̈ term (up to 6 rad/s²), is
entirely unmodelled. The initial transient is governed by the filter gains (α, <i>k</i><sub><i>r</i></sub>)
and the zero initial velocity estimate, which both observers share.

The structure bounds the model terms, but it cannot supply knowledge the prior lacks.
Cutting the initial peak needs a better prior (for example a rough <i>mgl</i>) or higher filter
gains.

#### 7.8.6 Ablations

Same trajectory, noise seed 42. `--ablations`.

| PI-LSTM variant | Diverged | <i>ẋ</i> steady | θ̇ steady | θ̇ post-shift | <i>M̂</i> rel. err @ 50 s |
|:---|:---|---:|---:|---:|---:|
| **default** (prior diag(2, 0.2)) | no | 0.0026 | 0.0225 | 0.0244 | 0.163 |
| prior diag(1, 0.1) | no | 0.0083 | 0.0233 | 0.0256 | 0.263 |
| prior diag(5, 0.5) | no | 0.0039 | 0.0265 | 0.0300 | 0.302 |
| prior = true <i>M</i>(π/2), pre-shift | no | 0.0019 | 0.0226 | 0.0248 | 0.043 |
| inertia frozen at prior (γ<sub><i>M</i></sub> = 0) | no | 0.0090 | 0.0266 | 0.0271 | 0.276 |
| **Euclidean-metric gradient** | **at 3.6 s** | – | – | – | – |
| <i>x</i> not cyclic | no | 0.0024 | 0.0226 | 0.0252 | 0.164 |
| random tanh features, no 2nd harmonic | no | 0.0020 | 0.0329 | 0.0564 | 0.054 |
| no friction adaptation | no | 0.0026 | 0.0225 | 0.0244 | 0.163 |
| unconstrained friction <i>F̂</i> = <i>W</i><sub><i>h</i></sub><sup><i>T</i></sup><i>h</i> | no | 0.0026 | 0.0249 | 0.0272 | 0.164 |

- **Metric.** The kinetic-energy metric is what makes the design work at all.
- **Inertia adaptation.** It is what gives the 3.5× better cart-velocity error: compare
  the frozen-inertia row.
- **Prior.** Every prior tried, from diag(1, 0.1) to diag(5, 0.5), is stable and beats
  Approach A on θ̇.
- **Harmonic features.** They matter for velocity estimation (2.3× on the post-shift error).
  Random features happen to give a better <i>M̂</i>, so capacity and conditioning trade off.
- **Friction.** Adapting it has no measurable effect on accuracy here: the rig's true
  friction is tiny (<i>b</i> = 0.05, <i>d</i> = 0.005). The dissipative form is justified by physics
  and by the passive twin of §7.3.4, and it is slightly better than the unconstrained form
  on accuracy too.
- **Actuator effects.** `--actuator-effects` adds the PCI-1711 dead-zone and 0.35 N Coulomb
  friction. The dead-zone bias pushes the open-loop cart into a bumper, so the scenario
  becomes non-smooth. In that stress run the PI-LSTM stayed ahead on θ̇ (steady
  0.025 vs 0.052). Both observers were equally poor on <i>ẋ</i> (about 0.033), because
  neither can see the input dead-zone. The diag(5, 0.5) prior diverged at 16 s in that run.

### 7.9 Structure versus black box

| | Black-box Lb-LSTM (A) | PI-LSTM (B) |
|:---|:---|:---|
| Hypothesis class | any <i>g</i>(<i>x</i>, <i>u</i>) that a 16-cell LSTM can represent | Euler–Lagrange systems |
| Prior knowledge | relative degree | + EL structure, joint types, <i>B</i>, cyclic <i>x</i>, inertia scale |
| Parameters on the rig | 1440 | 398 |
| Implied inertia | may be indefinite (5.7 % of samples) | ⪰ ε<sub><i>M</i></sub><i>I</i> always |
| Learned model energy | uncontrolled (frozen twin lost up to 0.55 J of a 0.56 J swing) | passive; conserved exactly with <i>u</i> = 0, <i>F</i> = 0 |
| Bound on Φ̂ | global, $\lVert W_h\rVert\sqrt L$ | certified per term, but quadratic in $\hat{\dot q}$ (semi-global) |
| Sensitivity to gain choice | forgiving (tanh saturation) | needs the kinetic metric and dimensionless scaling |
| Transfers to non-EL plants | yes | no |

**Why structure helps against parameter variations.** A +50 % mass step changes <i>M</i>, <i>P</i> and the
coupling at once. For the black box it is a change in an arbitrary function of (<i>x</i>, <i>u</i>, <i>h</i>), and
relearning spreads across all 1440 weights. Its implied input gain wanders without constraint,
including through negative values.

For the PI-LSTM, the same step is a change of a few physically meaningful coefficients.
Those coefficients live in a compact set of plausible models
(ε<sub><i>M</i></sub> ⪯ <i>M̂</i> ⪯ <i>M̄</i>, conservative <i>Ĝ</i>, dissipative <i>F̂</i>),
so every intermediate model during re-adaptation is itself a valid mechanical system. That
is why the post-shift error does not peak (§7.8.4).

The limitation is identifiability. The observer adapts toward whatever EL model reproduces
the measured *positions*. When the excitation does not separate <i>M</i><sub>22</sub> from <i>mgl</i>, the
learned <i>M̂</i><sub>22</sub> stays wrong while the ratio, and hence the velocity estimate, is
right.

### 7.10 Limitations

1. **Incomplete inertia identification** (§7.8.4). <i>M̂</i> ends with 16 % relative error,
   and <i>M</i><sub>22</sub> does not track the shift. The cause was later identified in Approach D (§9.4).
   The pendulum row of the equations of motion has no input, so it is homogeneous. With noisy
   regressors, fitting it shrinks the row's scale towards zero (errors-in-variables attenuation),
   while the ratio <i>mgl</i>/(<i>I</i> + <i>m</i><i>l</i><sup>2</sup>) survives, which is exactly the "right ratio, wrong scale" seen
   here. Approach D normalizes that row and adds integral concurrent learning, and it identifies
   the inertia to 0.19 %.
2. **No initial-transient improvement** (§7.8.5).
3. **The stability argument is semi-global** because of the quadratic Coriolis term (§7.4).
   Proposition 2's 1/ε<sub><i>M</i></sub> bound does not by itself prevent velocity-estimate
   escape.
4. **The static sub-networks have fixed feature layers.** Only their output layers adapt,
   whereas the friction LSTM adapts fully. Adapting the feature layers would need
   third-order terms in the inertia Jacobian.
5. **Dissipative friction** cannot represent energy-returning pre-sliding hysteresis.
6. **All results are simulation.** The robust gain <i>k</i><sub><i>s</i></sub> runs below the RISE bound (UUB
   regime), as in Approach A.
7. **A superseded variant is kept for reference.** `src/observers/physics_informed_lstm_observer.py`
   learns a residual on top of the *known* nominal <i>M</i>, <i>C</i>, <i>G</i>. Its adaptation law is not
   consistent with its stated Lyapunov function, so it is not used for any result.

---

## 8. Approach C: concurrent-learning Lb-LSTM observer

Approach C extends the black-box observer of Approach A with **concurrent learning (CL)**. An
online *history stack* of recorded operating points is selected to maximize the minimum singular
value of its data matrix. The weights then learn from the instantaneous observer error and from
the stored points at the same time. The aim is to keep identifying the model after the excitation
has died out, which the purely instantaneous law of Approach A cannot do without persistence of
excitation (PE).

In C's own benchmark (§8.9), models are trained on one weak-excitation (non-PE) trajectory and
tested open loop on four unseen inputs:

- **C is better in 13 of 16 cells, and in all 8 cells of the two multi-frequency tests.**
  On the chirp and the multisine, its 0.5 s pendulum-angle prediction error is 2.4× and 3.5×
  lower than A's.
- **C loses three cells.** It loses cart acceleration on the step doublet, and both
  pendulum-angle metrics on the slow, small-amplitude 1.2 rad/s sine (§8.9.3). One C win,
  0.5 s x on the step doublet, is a tie in practice (0.0025 vs 0.0026).
- **The rank condition λ_min(Ω) > 0 is reached 2.5 s into training and holds afterwards.**
  Over the same period the sliding-window excitation of the instantaneous regressor falls to
  about 10⁻⁹, so the trajectory is not PE.
- **The benefit comes from the history stack, not from any other change.** The same observer
  with the CL loop switched off ("Std law") is worse than both A and C on θ̈ in every test.

§11.6 then compares A and C on the shared benchmark, where neither was tuned.

### 8.1 The persistence-of-excitation bottleneck

An adaptive observer adapts its weights with a gradient of the output error,
$\dot{\hat\theta} = \Gamma\thinspace \Phi^{\prime}(t)^T e(t)$. The Lyapunov analysis of §5 makes the
state-estimation errors converge, $\Vert \tilde x_2\Vert  \to 0$. It does not make the parameter error
θ̃ = θ<sup>∗</sup> − θ̂ converge. Once <i>e</i> → 0, adaptation stops wherever
θ̂ happens to be. The parameter error then converges to zero only if the regressor is
**persistently exciting**:

$$\int_t^{t+T}\Phi^{\prime}(\tau)^T\Phi^{\prime}(\tau)\thinspace d\tau \ \ge\ \beta I \gt 0 \qquad \forall t \ge 0.$$

For the output layer of the LSTM, Φ<sub><i>h</i></sub>′ = <i>I</i><sub><i>n</i></sub> ⊗ <i>h</i><sup><i>T</i></sup>, so PE requires the hidden-state
trajectory $h(t) \in \mathbb{R}^{16}$ to keep visiting all 16 directions in every window of
length <i>T</i>. Normal operating trajectories do not do this:

- **Decaying commands** <i>u</i> = <i>A</i><i>e</i><sup>−<i>t</i>/τ</sup> sin ω<i>t</i> excite the plant only transiently.
  Afterwards <i>h</i>(<i>t</i>) follows a low-amplitude free swing.
- **Single-frequency commands** drive the plant onto one periodic orbit, which spans only a
  thin subspace of feature space.

The top row of Figure 13 measures this directly. For both commands, the 2 s sliding-window
Gramian $\int_{t-2}^{t}hh^T$ has λ<sub>min</sub> between 10⁻⁹ and 10⁻⁶ throughout, which in
practice is zero.

### 8.2 Concurrent learning and the rank condition

Concurrent learning (Chowdhary & Johnson [9]; Chowdhary et al. [23]) replaces the
persistence requirement with a condition on **recorded** data. Let
$\lbrace t_j\rbrace _{j=1}^N$ be a stored set of past instants with regressors Φ<sub><i>j</i></sub>′ = Φ′(<i>t</i><sub><i>j</i></sub>), and
let ε<sub><i>j</i></sub> = <i>ẍ</i>(<i>t</i><sub><i>j</i></sub>) − Φ̂(<i>t</i><sub><i>j</i></sub>) be the current model residual at each of them.
The adaptation law becomes

$$\dot{\hat\theta} = \Gamma\thinspace \Phi^{\prime}(t)^T e(t) \ +\ \Gamma_{CL}\sum_{j=1}^N \Phi^{\prime T}_j\big(\ddot x(t_j) - \hat\Phi(t_j)\big).$$

The second term is the negative gradient of the stack loss
$J = \tfrac12\sum_j\Vert \ddot x(t_j) - \hat\Phi(t_j)\Vert ^2$. It keeps acting after the trajectory has
stopped exciting the plant.

The requirement moves from the trajectory to the stack. The information matrix

$$\Omega = \sum_{j=1}^N \Phi^{\prime T}_j\Phi^{\prime}_j \ \ge\ \underline\lambda\thinspace  I \gt 0 \qquad\text{(rank condition)}$$

must be positive definite at *some* finite time <i>t</i><sub><i>r</i></sub>. This is an interval-excitation
requirement: it is met once during a transient, not on every window forever.

**Where the rank condition can hold.** Ω is a sum of <i>N</i> terms of rank at most <i>n</i> = 2,
so $\operatorname{rank}\Omega \le 2N$. For the full LSTM parameter vector (<i>p</i> = 4<i>dL</i> + <i>Ln</i> = 1440),
the condition would need <i>N</i> ≥ 720 stored points, each of which must be informative. That is
not achievable.

For the **readout** θ<sub><i>h</i></sub> = vec(<i>W</i><sub><i>h</i></sub>), the regressor is Φ<sub><i>h</i>,<i>j</i></sub>′ = <i>I</i><sub><i>n</i></sub> ⊗ <i>h</i><sub><i>j</i></sub><sup><i>T</i></sup>
and

$$\Omega_h = I_n \otimes \sum_j h_j h_j^T = I_n \otimes (H^TH),\qquad H = [h_1,\dots,h_N]^T \in \mathbb{R}^{N\times L},$$

so that λ<sub>min</sub>(Ω<sub><i>h</i></sub>) = σ<sub>min</sub>(<i>H</i>)<sup>2</sup>. This needs only <i>N</i> ≥ <i>L</i> = 16 points.
The rank condition is therefore imposed and monitored on the readout.

Since rank Ω ≤ <i>nN</i>, the condition needs <i>nN</i> ≥ <i>p</i> at the very least. That makes the
choice of parameter set decisive:

| Design | Parameter set | Required stored points |
|:---|:---|:---|
| C, full LSTM | <i>p</i> = 1440 | <i>N</i> ≥ 720 informative points: not achievable |
| **C, as implemented** | Readout only, <i>p</i> = 32 | <i>N</i> ≥ 16; reached 2.5 s into training (§8.8) |
| D (§9) | All <i>p</i> = 15 parameters of a linear Euler–Lagrange model | Gated on 60 windows and λ<sub>min</sub> ≥ 10<sup>−4</sup>; the gate opens after about 3 s |

Approach D was built to close this gap. Its model is linear in its parameters, so the rank condition
covers every parameter and the true plant lies inside the model class. In C, the gate weights also
receive the CL gradient, computed with the full Jacobian Φ<sub><i>g</i></sub>′(<i>t</i><sub><i>j</i></sub>), but without an
excitation guarantee (§8.6.3).

### 8.3 Architecture

![Observer block diagram, Approach C](figures/diagrams/approach_c_observer_block_diagram.svg)

**Diagram 8.** Block diagram of the CL-Lb-LSTM observer. Everything outside the dashed path is Approach
A, unchanged: the filter, the feedback χ, the robust term, the LSTM and its instantaneous
law. The dashed path adds the history stack. It records operating points with a Savitzky–Golay
acceleration proxy (§8.5) and feeds the recorded-data terms into the adaptation (§8.6). Diagram 9
(§8.4) details that path.

**What is inherited from Approach A.** The filter, the observer feedback χ, the robust
term, the LSTM memory ODEs, the analytical Jacobians (`src/adaptation/jacobian_engine.py`) and
the digital-twin extraction are A's code, unchanged. `CLLbLSTMObserver` subclasses
`LbLSTMObserver` and changes only the weight adaptation. `tests/test_cl_lstm_observer.py` checks
that with the CL loop disabled the two observers produce identical states and weights, to 1e-12.

| Weight block | Instantaneous loop | CL loop | Guarantee |
|:---|:---:|:---:|:---|
| Readout <i>W</i><sub><i>h</i></sub> (32 params) | γ<sub><i>h</i></sub> = 300 | γ<sub><i>CL</i></sub> = 50, implicit step | Rank condition monitored; convergence proof in §8.7 (for fixed features) |
| Gates <i>W</i><sub><i>c</i>,<i>i</i>,<i>f</i>,<i>o</i></sub> (1408 params) | γ<sub><i>g</i></sub> = 0 (off) | γ<sub><i>CL</i>,<i>g</i></sub> = 5, explicit step | Descent on the stack loss only; rank(Ω) ≤ 96 < 1408 |

### 8.4 History stack: singular-value-maximizing recording

![History stack and CL loops](figures/diagrams/approach_c_cl_pipeline.svg)

**Diagram 9.** The concurrent-learning data path. Encoder samples in a ring buffer give a delayed,
lag-free acceleration proxy. Candidate points pass a novelty gate. When the stack is full, a
candidate replaces the entry whose removal most increases λ<sub>min</sub>(Ω). The stack drives
the implicit readout step, which carries the rank guarantee, and the explicit gate step, which has
none.

`src/concurrent_learning/point_history_stack.py`. Each entry stores what is needed to re-evaluate
the network at the recorded operating point,
$[\zeta(t_j),\ \hat c(t_j),\ u(t_j),\ x_{meas}(t_j),\ \ddot x(t_j)]$, together with its regressor
row <i>r</i><sub><i>j</i></sub> = <i>h</i><sub><i>j</i></sub>. Given (ζ<sub><i>j</i></sub>, <i>ĉ</i><sub><i>j</i></sub>), the LSTM cell is a static map, so the stored point
can be re-evaluated exactly at the current weights.

**Policy** (Chowdhary & Johnson [10], adapted). For each candidate <i>r</i>, arriving at most
every 20 ms after a 2 s warm-up:

1. **Novelty gate.** Reject the candidate if $\Vert r - r_{last}\Vert \lt 0.05\thinspace \Vert r\Vert$, where <i>r</i><sub><i>last</i></sub>
   is the last recorded regressor. Near-duplicates from a slowly moving trajectory add no rank.
2. **Stack not full:** append.
3. **Stack full:** evaluate every single swap <i>j</i> → <i>r</i> in one batched eigen-decomposition,
   ```math
   \lambda_j^{\prime} = \lambda_{\min}\negthinspace \left(\Omega - r_jr_j^T + rr^T\right),\qquad j = 1..N,
   ```
   and replace $`j^\ast = \arg\max_j\lambda^{\prime}_j`$ only if $`\lambda^{\prime}_{j^\ast} \gt (1 + 10^{-3})\thinspace \lambda_{\min}(\Omega)`$.
4. **Rank-deficient phase.** While every swap leaves λ<sub>min</sub> = 0, rank the swaps that
   do not decrease λ<sub>min</sub> by the D-optimal score log det(Ω + δ<i>I</i>). This
   drives the stack to full rank.

**Monotonicity lemma.** For fixed regressors, λ<sub>min</sub>(Ω(<i>t</i>)) is non-decreasing:
every accepted swap increases it, and appends cannot decrease it. Once the rank condition
holds at <i>t</i><sub><i>r</i></sub>, therefore, λ<sub>min</sub>(Ω(<i>t</i>)) ≥ λ<sub>min</sub>(Ω(<i>t</i><sub><i>r</i></sub>)) for all
<i>t</i> ≥ <i>t</i><sub><i>r</i></sub>. The switched-system argument in §8.7 uses exactly this.
`test_lambda_min_never_decreases_once_full` checks it. When the gates adapt, the stored
regressors are re-evaluated at the current gates before every decision. The lemma then holds
between gate updates only.

**Why maximize λ_min.** Selecting on σ<sub>min</sub> keeps the most linearly independent points
and discards clustered, redundant data. On a stream consisting of an informative burst followed
by a collapsed regressor, the stack's λ<sub>min</sub> is more than 10³× that of the last <i>N</i>
(FIFO) buffer (`test_svm_selection_beats_fifo_on_decaying_excitation`).

### 8.5 Acceleration proxy: causal Savitzky–Golay differentiation

The CL residual needs <i>ẍ</i>(<i>t</i><sub><i>j</i></sub>), which is never measured. `SavitzkyGolayAccelerationProxy`
fits a degree-3 polynomial to the last <i>W</i> = 251 encoder samples (<i>T</i><sub><i>w</i></sub> = 0.25 s) by least
squares [18], then differentiates it twice at the **window centre** <i>t</i><sub><i>c</i></sub> = <i>t</i> − (<i>W</i> − 1)/2 · <i>T</i><sub><i>s</i></sub>:

$$\hat{\ddot q}(t_c) = c_2^T\thinspace [q(t-(W-1)T_s),\dots,q(t)]^T,\qquad c_2 = 2\thinspace [V^+]_{3,:},\ V_{ki} = \tau_k^{\thinspace i}.$$

- **Causal.** Only past samples are used. The 125 ms delay is harmless because CL learns from
  recorded data anyway. The observer keeps a ring buffer of its own (ζ, <i>ĉ</i>, <i>h</i>)
  snapshots, so each stack entry pairs the proxy with the network input at exactly <i>t</i><sub><i>c</i></sub>.
- **Unbiased and lag-free.** The centred window is exact for polynomials up to degree 3 and has
  zero phase at <i>t</i><sub><i>c</i></sub>.
- **Noise.** For i.i.d. encoder noise σ, the proxy's standard deviation is
  $\sigma\Vert c_2\Vert  \approx \sigma\sqrt{720\thinspace T_s/T_w^5} = 26.9\thinspace \sigma$ (both values are tested).
  With $\sigma_\theta = 0.5°/\sqrt3$ plus quantization, the proxy's RMS error on the training
  data is 0.14 rad/s² for θ̈ (about 10 % of RMS θ̈) and 0.004 m/s² for ẍ (about 2 %).
  Substituting the true accelerations at the stack points leaves the stack fit essentially
  unchanged, so proxy noise is not the limiting factor.
- **How it can be avoided.** Integral concurrent learning (Parikh et al. [11]) integrates the
  equations of motion over a window, so each stored entry needs only positions, velocities and
  $\int u$. Approach D does this (§9.3). Its velocity smoother has noise gain 8.5, against about
  260 for a second derivative over the same 0.1 s window. For C the proxy was not the binding
  limit; the readout-only rank condition above was. Kamalapurkar et al. [24] estimate the state
  derivative with a dynamic estimator instead.

### 8.6 Adaptation laws

With θ = [θ<sub><i>g</i></sub><sup><i>T</i></sup>, θ<sub><i>h</i></sub><sup><i>T</i></sup>]<sup><i>T</i></sup>, <i>H</i>, <i>A</i> = [<i>ẍ</i><sub>1</sub>, …, <i>ẍ</i><sub><i>N</i></sub>]<sup><i>T</i></sup> and
<i>E</i> = <i>A</i> − <i>H</i><i>W</i><sub><i>h</i></sub> (the <i>N</i> × <i>n</i> residual matrix):

#### 8.6.1 Readout (dual loop)

$$\dot W_h = \underbrace{\gamma_h\thinspace  h(t)\thinspace e(t)^T}_{\text{instantaneous (Approach A)}} \ +\ \underbrace{\gamma_{CL}\thinspace (B - \Omega_r W_h)}_{\gamma_{CL}\sum_j h_j(\ddot x_j - W_h^Th_j)^T},\qquad \Omega_r = H^TH,\ B = H^TA.$$

The CL term is affine in <i>W</i><sub><i>h</i></sub> and stiff: <i>T</i><sub><i>s</i></sub>γ<sub><i>CL</i></sub>λ<sub>max</sub>(Ω<sub><i>r</i></sub>) can exceed 2.
It is therefore integrated **implicitly** (IMEX Euler):

$$W_h^{+} = (I + T_s\gamma_{CL}\Omega_r)^{-1}\big(W_h + T_s\gamma_h h e^T + T_s\gamma_{CL}B\big).$$

This step is unconditionally stable. Its fixed point is the stack least-squares readout
$W_{\mathcal H} = \Omega_r^{-1}B$, the **CL fixed point**. `test_implicit_readout_step_solves_the_implicit_equation`
verifies the step at <i>T</i><sub><i>s</i></sub>γλ<sub>max</sub> ≫ 2.

#### 8.6.2 Gates (CL loop only)

$$\dot\theta_g = \gamma_{CL,g}\sum_j \Phi^{\prime}_g(t_j)^T(\ddot x_j - \hat\Phi_j),\qquad \big[\Phi^{\prime T}_g w\big]_j = \mathrm{vec}\negthinspace \big(\zeta_j\thinspace (\delta_j \odot \mathrm{tile}(W_h w, 4))^T\big),$$

where δ<sub><i>j</i></sub> are the gate sensitivities at (ζ<sub><i>j</i></sub>, <i>ĉ</i><sub><i>j</i></sub>) (§6.2). The stack
sum reduces to a single product, vec(<i>Z</i><sup><i>T</i></sup> BACK), computed in one batched LSTM
pass. It matches the explicit Kronecker Jacobian to 1e-16. The norm bound
$\Vert \theta\Vert  \le \bar W = 80$ is enforced after each step, as in Approach A. Training the
inner feature layers on recorded data while the outer layer adapts online is related to the
asynchronous deep MRAC of Joshi et al. [25].

#### 8.6.3 What the gate loop does and does not guarantee

For a fixed stack, both CL loops are gradient flows of the same stack loss <i>J</i>. The readout step
has gain γ<sub><i>CL</i></sub> and the gate step γ<sub><i>CL</i>,<i>g</i></sub>. <i>J</i> is therefore non-increasing under
the CL dynamics alone. There is **no** parameter-convergence guarantee for θ<sub><i>g</i></sub>. The loop
is a first-order Taylor linearization of a nonlinear-in-parameters model, and rank(Ω) for the
gate block is far below its dimension. Gate learning is kept because it is what makes the model
generalize. With frozen random gates, even the best least-squares readout for those features
predicts the unseen tests worse than Approach A. The price is that the readout keeps tracking a
slowly moving fixed point $W_{\mathcal H}(\theta_g(t))$ instead of settling (§8.8).

### 8.7 Stability and convergence under concurrent learning

The proofs cover the readout with **fixed features** (γ<sub><i>g</i></sub> = γ<sub><i>CL</i>,<i>g</i></sub> = 0). This is
the "C, frozen gates" configuration of §8.8, available as `gamma_cl_gates=0`.

**Setting.** On the compact set of trajectories, write <i>g</i>(<i>x</i>, <i>u</i>) = <i>W</i><sup>∗<i>T</i></sup><i>h</i> + ε(<i>t</i>),
with $\Vert \varepsilon\Vert  \le \bar\varepsilon$. Here ε collects the approximation error
and the effect of evaluating the features at <i>x̂</i>. At the stack points,
<i>ẍ</i><sub><i>j</i></sub> = <i>W</i><sup>∗<i>T</i></sup><i>h</i><sub><i>j</i></sub> + ε<sub><i>j</i></sub> + δ<sub><i>j</i></sub>, with δ<sub><i>j</i></sub> the proxy error. Let
<i>W̃</i> = <i>W</i><sup>∗</sup> − <i>Ŵ</i><sub><i>h</i></sub> and <i>z</i> = (<i>x̃</i><sub>1</sub>, η, ν, <i>r</i>). The filter algebra of §5.3
gives, with <i>P</i> ≥ 0 the RISE auxiliary function of §5.5 [6],

$$\dot V_0 + \dot P \le -W_0(z) := -\alpha\big(\Vert \tilde x_1\Vert ^2 + \Vert \eta\Vert ^2 + \Vert \nu\Vert ^2\big) - k_r\Vert r\Vert ^2,$$

valid when <i>k</i><sub><i>s</i></sub> satisfies Lemma 1, i.e. dominates the bounds on <i>N</i> = <i>g</i> − Φ̂ and
<i>Ṅ</i>/α in integral, not pointwise. <i>N</i> is bounded because projection keeps
$\Vert \hat\theta\Vert  \le \bar W$. The observer is discontinuous (sgn), so solutions are taken in the
Filippov sense, and the nonsmooth LaSalle–Yoshizawa corollaries of Fischer, Kamalapurkar & Dixon
[8] apply.

**Theorem 1 (instantaneous law: the state converges, the parameters need not).**
With γ<sub><i>CL</i></sub> = 0: <i>W</i><sub>0</sub>(<i>z</i>(<i>t</i>)) → 0, so <i>x̃</i><sub>1</sub>, <i>x̃</i><sub>2</sub> → 0, and θ̂
stays bounded. The readout dynamics are $\dot{\tilde W} = -\gamma_h h e^T$, and since <i>e</i> → 0,
$\dot{\tilde W} \to 0$. LaSalle–Yoshizawa gives no information about <i>W̃</i>, whose limit set
is every <i>W̃</i><sub>∞</sub> compatible with the trajectory. Concluding <i>W̃</i> → 0 requires
PE of <i>h</i>(<i>t</i>). The weights **stall**, wherever the transient leaves them.

**Theorem 2 (concurrent learning: the state and parameters converge together).**
Let the rank condition hold from <i>t</i><sub><i>r</i></sub> on: $\lambda_{\min}(\Omega_r(t)) \ge \underline\lambda \gt 0$
for all <i>t</i> ≥ <i>t</i><sub><i>r</i></sub>. The monotonicity lemma of §8.4 guarantees this with
$\underline\lambda = \lambda_{\min}(\Omega_r(t_r))$. In the interior of the projection ball,

$$\dot{\tilde W} = -\gamma_h h e^T - \gamma_{CL}\Omega_r\tilde W - \gamma_{CL}E_{\mathcal H},\qquad E_{\mathcal H} = \textstyle\sum_j h_j(\varepsilon_j + \delta_j)^T.$$

Take $`V_W = \frac{1}{2\gamma_{CL}}\Vert \tilde W\Vert _F^2`$. Using $`\Vert h\Vert  \le \sqrt L`$ (because $`|h_i| \lt 1`$)
and letting $`c = (\gamma_h/\gamma_{CL})\sqrt L`$,

$$\dot V_W \le -\underline\lambda\Vert \tilde W\Vert ^2 + c\thinspace \Vert \tilde W\Vert \thinspace \Vert e\Vert  + \Vert E_{\mathcal H}\Vert \thinspace \Vert \tilde W\Vert ,$$

with the projection only adding non-positive terms. For the composite
<i>V</i> = <i>V</i><sub>0</sub> + <i>P</i> + β<i>V</i><sub><i>W</i></sub>, use $\Vert e\Vert  \le \Vert \tilde x_1\Vert  + \Vert \nu\Vert$ and Young's inequality twice:

$$\dot V \le -\tfrac{\alpha}{2}\big(\Vert \tilde x_1\Vert ^2 + \Vert \nu\Vert ^2\big) - \alpha\Vert \eta\Vert ^2 - k_r\Vert r\Vert ^2 - \tfrac{\beta\underline\lambda}{2}\Vert \tilde W\Vert ^2 + \frac{\beta}{\underline\lambda}\sup_t\Vert E_{\mathcal H}\Vert ^2,\qquad 0 \lt \beta \le \frac{\alpha\underline\lambda}{4c^2}.$$

1. **Ideal case** (ε<sub><i>j</i></sub> = δ<sub><i>j</i></sub> = 0). <i>V̇</i> ≤ −<i>W</i>(<i>z</i>, <i>W̃</i>) with <i>W</i>
   positive definite in *both* <i>z</i> and <i>W̃</i>. By LaSalle–Yoshizawa,
   <i>z</i> → 0 **and** <i>W̃</i> → 0: the parameters converge to the true readout
   without PE. Once <i>e</i> has converged, the <i>W̃</i> subsystem is exponentially stable with rate
   at least $\gamma_{CL}\underline\lambda$.
2. **General case.** The system is uniformly ultimately bounded, and
   ```math
   \limsup_{t\to\infty}\Vert \tilde W(t)\Vert  \le \frac{\bar e_{\mathcal H} + c\thinspace \limsup\Vert e\Vert }{\underline\lambda},\qquad \bar e_{\mathcal H} = \sup\Vert E_{\mathcal H}\Vert  \le \sqrt L\thinspace N(\bar\varepsilon + \bar\delta).
   ```
   The ball shrinks as the stack becomes more informative ($\underline\lambda\uparrow$) and as the
   model and proxy errors vanish.
3. **Switching.** Ω<sub><i>r</i></sub>(<i>t</i>) and $E_{\mathcal H}(t)$ are piecewise constant, changing at stack
   updates. <i>V</i> is a common Lyapunov function for all of the resulting subsystems, and
   $\underline\lambda$ bounds every one of them. No dwell-time condition is needed.

The theorem is checked directly: with realizable targets, no excitation at all
(<i>y</i> = <i>x̂</i>, <i>u</i> = 0) and the instantaneous law off, $\Vert \hat W_h - W^\ast\Vert$ decays at least
as fast as $e^{-\gamma_{CL}\underline\lambda t}$ and falls by more than 10³
(`test_cl_converges_exponentially_to_true_parameters_without_excitation`). The standard law on
the same data does not move (`test_standard_law_does_not_identify_without_excitation`).

In the tuned configuration, <i>k</i><sub><i>s</i></sub> = 0.2 lies below the RISE bound (§5.5). The observer part is
therefore UUB rather than asymptotic, and case 2 applies.

### 8.8 Validation under non-PE excitation

`experiments/run_cl_validation.py`, stage 1 (seed 0, 60 s, encoder noise and quantization on).
The training commands are 3<i>e</i><sup>−<i>t</i>/8</sup> sin(1.6<i>t</i>) and 1.5 sin(2<i>t</i>), both near the hanging
equilibrium. The initial cart state is chosen so the cart stays centred on the track.

![Rank condition and parameter convergence](figures/approach_c/rank_condition.png)

**Figure 13.** Left column: the decaying command. Right column: the single-frequency command. Row 1:
history-stack λ<sub>min</sub>(Ω) against the sliding-window excitation of the instantaneous
regressor. Row 2: distance of each readout to its own CL fixed point $W_{\mathcal H}$ (every
observer records a stack; only C adapts on it). Row 3: readout drift,
$\Vert \hat\theta_h(t) - \hat\theta_h(t-5\thinspace \mathrm{s})\Vert /5$. Row 4: online θ̈ model error.

> **What it shows.**
> - **Row 1.** After 2.5–2.7 s the stack's information (orange) jumps from zero to about 10⁻²
>   and stays there, while the excitation in any 2 s window of the live data (grey) is 10⁻⁸ to
>   10⁻⁶, effectively zero.
> - **Row 2.** The standard law (green) stops about 10 (left) or 6 (right) away from the best
>   least-squares fit of its own recorded data. C with frozen gates (yellow) converges to within
>   0.01 of it. Deployed C (orange) stays at 0.3–0.6.
> - **Row 3.** The drift shows that the standard law and A slow down to about 0.01/s, frozen-gate
>   C settles almost completely (10⁻³/s), and deployed C keeps moving at 0.2–0.3/s.
> - **Row 4.** C's model error drops faster early on, but late in the decaying run it is higher
>   than A's (about 0.1 against 0.03).
>
> **What it means.** The live data stop teaching anything within seconds, but the stored data
> keep enough information to identify the readout. That is the theory of §8.7 seen in
> simulation. Without the stack, learning simply stalls (Theorem 1). With fixed gates the
> readout converges (Theorem 2). With learning gates it keeps chasing a moving target. That
> trade buys better generalization (§8.9).

| | Decaying command | Single frequency |
|:---|:---:|:---:|
| Rank condition met at | 2.53 s | 2.73 s |
| Stack λ_min(Ω) / λ_max(Ω) at 60 s (C) | 0.0117 / 19.2 | 0.0205 / 31.0 |
| Instantaneous 2 s-window λ_min at 60 s | 4.1e-9 | 9.9e-8 |
| Stack decisions (C): appended / replaced / rejected (novelty, no gain) | 48 / 591 / 974, 1281 | 48 / 905 / 958, 983 |
| ‖Ŵ_h − W_H‖ at 60 s: Std law / C / C frozen gates | 9.63 / 0.313 / 0.025 | 6.05 / 0.62 / 0.0051 |
| Median readout drift, t ≥ 40 s [1/s]: Std / C / C frozen gates | 0.012 / 0.172 / 0.00074 | 0.081 / 0.352 / 0.030 |

In detail:

- **The rank condition holds without PE.** The stack reaches full rank within 3 s, and
  λ<sub>min</sub>(Ω) keeps growing to about 10⁻². The instantaneous excitation over the
  same period is 4–7 orders of magnitude smaller.
- **The standard law stalls.** Its drift falls to 0.012/s while it sits 9.6 away from the
  least-squares readout of the data it has itself recorded. This is Theorem 1: the state error
  has converged, so adaptation has stopped.
- **CL with frozen gates converges to a constant.** This is Theorem 2. The readout reaches the
  CL fixed point to within 0.025 (decaying command) and then stops moving (drift 7×10⁻⁴/s).
  Under the single-frequency command, it settles once the stack stops improving, at about 55 s.
- **The deployed configuration (gate CL on) is not constant.** Its readout stays within
  0.3–0.6 of the fixed point, but that fixed point keeps moving as the gates descend the stack
  loss, so the drift is 0.17–0.35/s. This is the trade-off stated in §8.6.3.
- **CL trades local accuracy for a global model.** In row 4, C's late-phase θ̈ error on the
  training trajectory is higher than A's (0.12 vs 0.03, decaying command). CL fits the diverse
  stored transient; the instantaneous law tracks whatever small-amplitude motion is current.
  §8.9 shows which of the two generalizes.

### 8.9 Open-loop predictor benchmark

`src/identification/benchmark_predictor.py`, driven by `experiments/run_cl_validation.py` stage 2.
This is C's own benchmark; §11.6 repeats the comparison on the shared benchmark.

#### 8.9.1 Protocol

1. **Training data.** All observers see the same decaying non-PE trajectory, with the same
   input normalization, <i>L</i> = 16 and the same random gate initialization (per seed). The only
   difference between them is the adaptation law.
2. **Models.**
   - **A**: Approach A, the instantaneous law on all 1440 weights, using its validated gains.
   - **C**: C's defaults (§8.10).
   - **Std law**: C with the CL loop disabled (ablation).
3. **Freezing.** Each model is frozen at 60 s. The LSTM is decoupled from the observer feedback
   using A's `LbLSTMDigitalTwin` (§6.5), unchanged.
4. **Test inputs.** Four unseen inputs from the hanging equilibrium: A's step doublet and chirp
   (from rest), a multisine, and a 1.2 rad/s sine. The last two start from a drift-cancelling
   cart state so the true cart never reaches the bumpers, which no twin models.
5. **Seeds.** 3 seeds; each changes the gate initialization and the encoder-noise realization.

#### 8.9.2 Metrics

The **primary** metrics are both normalized as NMSE = MSE / Var(truth). A score of 1 equals
predicting the mean.

- **One-step NMSE of ẍ and θ̈.** Φ̂ is evaluated on the *true* states, with the LSTM
  memory integrated along them. It measures model error alone.
- **Short-horizon NMSE of x and θ.** Every 0.5 s the twin restarts from the true state (and the
  teacher-forced memory), then runs open loop until the next restart. Errors are scored over all
  windows. This measures multi-step prediction over the horizon a model-based estimator or
  controller would actually use. The θ values are the informative ones: cart displacement over
  0.5 s is small compared with the variance of x over the whole test, so every x score is about
  10⁻³.

**Why full-length free runs are not used as the headline metric.** All the tests run near the
**hanging** equilibrium; the upright one cannot be held by a prescribed open-loop input. There
the linearized plant has poles
$\lbrace 0,\ -0.019,\ -0.020 \pm 2.537j\rbrace$. Two things follow:

- **Cart.** The cart is a free double integrator with a very slow damping pole, so any constant
  error in the modelled force integrates twice into position drift.
- **Pendulum.** The pendulum is a lightly damped oscillator (ζ ≈ 0.008), so any error
  in its natural frequency accumulates as phase error and is never damped out.

Neither error is removed without output feedback. Over 8–15 s free runs every model's error
grows without bound, and the free-run score depends more on how the errors accumulate than on
how good the model is. There is no positive real pole in this regime. The upright
configuration, with its pole at + 2.52 s⁻¹, would diverge exponentially, but it is not what is
tested. Full-length free-run NMSE is still recorded in `predictor_benchmark.csv` as a secondary
diagnostic (§8.9.4). The shared benchmark adopts the same two primary metrics (§11.1).

#### 8.9.3 Results

Medians over 3 seeds; lower is better; the better of A and C is in bold.

| Test | Model | one-step NMSE θ̈ | one-step NMSE ẍ | 0.5 s NMSE θ | 0.5 s NMSE x |
|:---|:---|---:|---:|---:|---:|
| Chirp 0.3–1.2 Hz | A | 0.863 | 0.772 | 0.118 | 0.0086 |
| | **C** | **0.538** | **0.240** | **0.050** | **0.0021** |
| | Std law | 1.597 | 0.759 | 0.215 | 0.0083 |
| Multisine | A | 1.070 | 0.346 | 0.145 | 0.0023 |
| | **C** | **0.432** | **0.276** | **0.042** | **0.0017** |
| | Std law | 2.011 | 0.373 | 0.270 | 0.0024 |
| Step doublet | A | 0.453 | **0.372** | 0.048 | 0.0026 |
| | **C** | **0.406** | 0.420 | **0.037** | **0.0025** |
| | Std law | 1.016 | 0.386 | 0.110 | 0.0026 |
| Sine 1.2 rad/s | A | **10.87** | 0.311 | **0.349** | 0.0016 |
| | **C** | 14.26 | **0.213** | 0.364 | **0.0010** |
| | Std law | 22.40 | 0.289 | 0.716 | 0.0015 |

![Prediction benchmark](figures/approach_c/prediction_benchmark.png)

**Figure 14.** The frozen A (blue) and C (orange) models on the four unseen test inputs. Top: one-step
acceleration error. Bottom: 0.5 s position-prediction error. Bars are medians over 3 seeds;
whiskers span min to max; the dashed line is NMSE = 1.

> **What it shows.** On the chirp and multisine, C's bars are lower in every panel, by up to
> 3.5×. On the step doublet the two are close, with A ahead only on cart acceleration. On the
> slow 1.2 rad/s sine both models score above 1 on pendulum acceleration (11 and 14), meaning
> both are worse than predicting the average there. The whiskers are long, often spanning a
> factor of 10.
>
> **What it means.** C's memory of the early, rich part of the training run lets it predict
> inputs that mix several frequencies much better than A. Neither black box handles the slow,
> small-amplitude sine. With only 3 seeds and wide spreads, the smaller differences are not
> conclusive.

![Chirp short-horizon predictions](figures/approach_c/short_horizon_chirp.png)

**Figure 15.** Chirp test, seed 0. Each model predicts the pendulum angle 0.5 s ahead, and is
restarted from the true state every 0.5 s. Black: truth. Blue: A. Orange: C.

> **What it shows.** The vertical jumps every 0.5 s are the restarts, where each prediction is
> reset to the truth. Between restarts, A's predictions often run away from the truth, for
> example to 0.19 rad at 11 s and 0.16 rad at 14 s where the truth peaks near 0.11 rad. C's
> predictions mostly stay on the black curve.
>
> **What it means.** The size of those jumps is exactly what the 0.5 s NMSE scores. C's model
> drifts less over the half-second a model-based controller would actually look ahead.

**Strength: multi-frequency tracking.** On the chirp and the multisine, C wins every metric. Its
one-step θ̈ error is 1.6× (chirp) and 2.5× (multisine) lower than A's, and its 0.5 s θ error is
2.4× and 3.5× lower. These inputs sweep or mix frequencies that the training trajectory visited
only during its transient. The history stack retains that transient; A's instantaneous law used
it only while it lasted.

**Trade-offs.**

- **Step doublet, cart acceleration.** A predicts ẍ better (0.372 vs 0.420). C is still better
  on θ̈ and on the 0.5 s θ prediction for this input.
- **Slow 1.2 rad/s sine, pendulum channel.** A is better on θ̈ (10.9 vs 14.3) and on 0.5 s θ
  (0.349 vs 0.364). This test drives the pendulum far below resonance, with small θ̈
  (RMS 0.13 rad/s²), so every model's θ̈ NMSE is far above 1. It resembles the low-amplitude
  late phase of the training run that the instantaneous law tracks (Figure 13, row 4). The stack,
  selected for diversity, gives that regime little weight.
- **Seed spread.** The spread across seeds is wide for both methods (Figure 14 whiskers). With
  3 seeds, the step-doublet θ̈ and 0.5 s x differences are within the spread.

**Ablation.** With the CL loop off, the same observer is worse than A on θ̈ in every test
(1.9–2.2× A's one-step θ̈ NMSE). The gain comes from the history stack and the gate loop it
drives, not from freezing the gates or from any other change to the observer.

#### 8.9.4 Secondary diagnostic: full-length free runs

Medians over 3 seeds, full test horizon of 8–15 s:

| Free-run NMSE (x / θ) | Step doublet | Chirp | Multisine | Sine 1.2 rad/s |
|:---|:---:|:---:|:---:|:---:|
| A | 0.33 / 1.77 | 3.95 / 1.53 | 6.98 / 5.10 | 5.73 / 83.9 |
| C | 2.14 / 11.7 | 5.27 / 0.78 | 436 / 2095 | 175 / 8564 |
| Std law | 0.60 / 1.56 | 2.97 / 1.72 | 6.14 / 4.78 | 4.21 / 41.8 |

Almost every entry exceeds 1: long open-loop runs of this marginally stable plant are not
predictive for any model (§8.9.2). C's twin is nonetheless **less robust in long free runs** on the
multisine and sine tests, where its errors grow by orders of magnitude. The gate loop fits the
stored points well, but it does not constrain the twin's own closed-loop dynamics away from them.
The only free-run win for C is θ on the chirp. The frozen C model is therefore not suitable as
a long-horizon simulator.

### 8.10 Configuration

Defaults of `CLLbLSTMObserverConfig`:

| Parameter | Default | Role |
|:---|:---:|:---|
| `alpha, k_r, k_s, b_c, b_h, gamma_out` | 4, 8, 0.2, 5, 5, 300 | Approach A observer gains, unchanged |
| `gamma_gates` | 0 | Instantaneous gate law (A uses 30); off in C |
| `gamma_cl` | 50 | Readout CL gain (implicit step) |
| `gamma_cl_gates` | 5 | Gate CL gain (explicit step); 0 gives the frozen-gate configuration of Theorem 2 |
| `cl_normalize_outputs` | False | Optional weighting Λ = diag(1/Var <i>ẍ</i><sub><i>i</i></sub>) of the CL residuals. It performed worse on the benchmark and is off. |
| `stack_capacity` | 48 | <i>N</i> ≥ <i>L</i> is required for the rank condition |
| `record_start, record_interval` | 2 s, 20 ms | Warm-up (observer transient) and candidate spacing |
| `novelty_tol, min_rel_improvement` | 0.05, 1e-3 | Recording-policy thresholds (§8.4) |
| `sg_window, sg_order` | 0.25 s, 3 | Acceleration proxy (§8.5) |
| `w_bar` | 80 | $\Vert \theta\Vert$ bound; about 19 of it is the random gate initialization |

These defaults were chosen with the 3-seed benchmark of §8.9 itself, among a small set of variants
(frozen or CL-driven gates, gate gain 1–20, output weighting on or off, capacity 48–160). The
test inputs were fixed before that choice and were not changed afterwards. That benchmark is
therefore a validation set, not an untouched hold-out, and its margins should be read that way.
The shared benchmark's held-out inputs (§11.6) are the independent test.

The validation script sets `OMP_NUM_THREADS=1` itself. Parallel runs without it oversubscribe
BLAS threads and run many times slower.

### 8.11 Limitations

- **Scope of the proof.** The convergence proof (§8.7) covers the readout with fixed features. The
  deployed configuration adapts the gates through the CL loop, which improves generalization but
  has no parameter-convergence guarantee and keeps the readout moving.
- **Evidence base.** C's own benchmark uses three seeds and a single training trajectory, in
  simulation only (the dead-zone/stiction model is off, as in Approach A's identification study).
  §11.6 adds five seeds on three scenarios.
- **No change detection.** After a plant change the stack keeps old data (§11.6, finding 3).
- **Free-run robustness.** C's frozen twin is less robust than A's in long free runs (§8.9.4).
- **Stack conditioning.** λ<sub>max</sub>/λ<sub>min</sub> of the stack is about 10³. Weak
  feature directions stay poorly identified, which caps how closely $W_{\mathcal H}$ can match
  the ideal readout.

---

## 9. Approach D: physics-structured observer with integral concurrent learning

Approach D (PI-ICL) combines the two ideas that worked best in Approaches B and C:

- **From B**, the Euler–Lagrange structure of the model. The inertia is symmetric and positive
  definite, the Coriolis term comes from the Christoffel symbols, gravity is the gradient of a
  potential, friction is dissipative, and the cart position is cyclic.
- **From C**, concurrent learning. A history stack of recorded data identifies the model after
  the excitation that produced that data is gone.

To make the two fit, every sub-model is written **linearly** in its parameters. The rank
condition then applies to the *whole* parameter vector, and the true rig is representable
exactly. The stack stores *integration windows*, not points, so no acceleration estimate is ever
needed (integral CL [11]).

![Observer block diagram, Approach D](figures/diagrams/approach_d_observer_block_diagram.svg)

**Diagram 10.** Block diagram of the PI-ICL observer. The filter, the feedback χ and the robust
term are those of §5. The model is a linear-in-parameters Euler–Lagrange model (§9.2). The dashed
path is integral concurrent learning, detailed in Diagram 11 (§9.5).

B's main open problem was incomplete inertia identification: 16 % error, and <i>M̂</i><sub>22</sub> does
not follow a change of the pendulum (§7.10). Approach D identifies all four rigid-body
parameters and re-identifies them after the plant changes.

### 9.1 Results at a glance

B's extreme-condition scenario and metrics (§7.8.1): a 50 s run starting 0.5 rad from upright,
±1° encoder noise, and pendulum mass and inertia +50 % at 25 s. Medians over 5 seeds.

| | A: Lb-LSTM | B: PI-LSTM | **D: PI-ICL** | D, CL off |
|:---|---:|---:|---:|---:|
| θ̇ RMSE, pre-shift 15–25 s [rad/s] | 0.060 | 0.030 | **0.019** | 0.106 |
| θ̇ RMSE, post-shift 25–30 s | 0.046 | 0.022 | **0.018** | 0.093 |
| θ̇ RMSE, steady 35–50 s | 0.036 | 0.020 | **0.019** | 0.061 |
| ẋ RMSE, steady 35–50 s [m/s] | 0.0057 | 0.0025 | **0.0018** | 0.0055 |
| Peak θ̇ error after the step, 25–27 s | 0.110 | 0.054 | **0.045** | 0.196 |
| Peak θ̇ error, initial transient 0–2 s | **0.440** | 0.459 | 0.533 | 0.533 |
| Inertia error $\lVert\hat M - M\rVert/\lVert M\rVert$ @ 50 s | — | 16.3 % | **0.19 %** | 21.9 % |
| Online θ̈ model NMSE, steady | 0.0062 | 0.0010 | **0.0005** | 0.0216 |

- **Velocity estimation.** D is the best of the four in every steady and post-shift window. The
  seed ranges do not overlap: D's worst steady θ̇ RMSE (0.0196) is below B's best (0.0199).
- **Identification.** The inertia matrix is identified to 0.2–0.3 % instead of 16 %.
  - **Mass and coupling.** M+m and ml are within 1 % before and after the step.
  - **Pendulum inertia and gravity.** I+ml² and mgl are within 4–8 % (median). These two are
    identifiable only through the weak cart–pendulum coupling (§9.6).
- **Plant change.** The change is detected 0.45–0.50 s after the step in every seed, with no
  false alarms, and the parameters are re-identified about 4 s later.
- **The price.** The initial transient is worse (peak 0.53 vs 0.46 rad/s): D's
  instantaneous gain is small, and the stack needs about 3 s of windows before CL acts.
- **The history stack does the work.** With CL off, the same observer is worse than A.

### 9.2 Model: linear-in-parameters Euler–Lagrange structure

`src/observers/el_linear_model.py`. For <i>q</i> = [<i>x</i>, θ] and <i>B</i> = [1, 0]<sup><i>T</i></sup>:

$$M(q)\ddot q + C(q,\dot q)\dot q + G(q) + F(\dot q) = Bu$$

$$M(q) = \sum_{e=(i\le j)}\sum_k \theta_{e,k}\thinspace \rho_k(q)\thinspace E_e,\qquad C\dot q = \dot M\dot q - \tfrac12\partial_q(\dot q^TM\dot q),\qquad G = \partial_q P,\ P = \sum_{k\ge1} w_{G,k}\rho_k(q),$$

$$F = \mathrm{diag}(d_v)\thinspace \dot q + \mathrm{diag}(d_c)\tanh(\dot q / v_c),\qquad d_v, d_c \ge 0.$$

The features ρ(<i>q</i>) = [1, cos θ, sin θ] are B's feature layer (§7.2.3), with <i>x</i>
cyclic, so it is not embedded. With first harmonics (<i>K</i> = 1) there are <i>p</i> = 15 parameters. The
constant feature is left out of the potential, because it has zero gradient and would be
unidentifiable.

**Two optional terms for a real rig.** Both are off in simulation, where the plant has neither,
and on in the rig evaluation (§12.5.4). Each adds one parameter that enters linearly, so the ICL
identity of §9.3 and both adaptation laws apply unchanged (<i>p</i> = 17 with both). Approach B
has the same two forces as an optional parameter block X, adapted by its own Lyapunov law.

- `constant_force`: a constant force <i>f</i><sub>0</sub> on the cart, for example gravity along a slightly
  tilted track, (<i>M</i> + <i>m</i>)<i>g</i> sin α. It is the gradient of the potential <i>f</i><sub>0</sub><i>x</i>,
  so <i>G</i> stays conservative and every invariant below still holds.
- `command_sign_force`: a force <i>k</i><sub><i>u</i></sub> tanh(<i>u</i>/ε) along the command, with ε = 0.05 N. It models a
  drive that adds its own friction compensation to the command, as the Feedback DAC block does
  (§12.5.3). It belongs to the actuation, not to the plant, so the power balance becomes
  d(<i>T</i> + <i>P</i>)/d<i>t</i> = <i>q̇</i><sup><i>T</i></sup>(<i>Bu</i> + <i>k</i><sub><i>u</i></sub><i>B</i> tanh(<i>u</i>/ε) − <i>F</i>), and the regressors take
  <i>u</i> as an extra argument. <i>k</i><sub><i>u</i></sub> is projected onto <i>k</i><sub><i>u</i></sub> ≥ 0, like the friction
  coefficients: a drive compensates along the command, never against it.

| Invariant | How it holds |
|:---|:---|
| <i>M</i> = <i>M</i><sup><i>T</i></sup> | By construction: the parameters are its unique entries |
| <i>Ṁ</i> − 2<i>C</i> skew-symmetric | By construction: Christoffel symbols of <i>M</i> |
| <i>G</i> conservative | By construction: $G = \nabla P$ |
| Power balance $\frac{d}{dt}(T + P) = \dot q^T(Bu - F)$ | Follows from the three rows above |
| <i>q̇</i><sup><i>T</i></sup><i>F</i> ≥ 0 (passive friction) | Projection onto <i>d</i><sub><i>v</i></sub>, <i>d</i><sub><i>c</i></sub> ≥ 0 (exact, a clip) |
| <i>M</i>(<i>q</i>) ⪰ ε<sub><i>M</i></sub><i>I</i> | Projection onto a convex set (§9.5) |
| <i>M</i>, <i>P</i> independent of <i>x</i> | By construction (cyclic coordinate) |

Positive-definiteness moves from B's Cholesky parametrization (valid for every θ) to a
projection. This is the price of linearity. The set
$\lbrace \theta : M(q_g;\theta) \succeq \epsilon_M I\rbrace$ over a grid of angles <i>q</i><sub><i>g</i></sub> is an intersection
of LMIs, each linear in θ, so it is convex.

**Exactness.** The true rig is one point of this family:
$\theta^\ast = \lbrace m_{11} = M+m,\ m_{12} = ml\cos\theta,\ m_{22} = I + ml^2,\ P = mgl\cos\theta,\ d_v = (b, d)\rbrace$.
It reproduces the plant's accelerations to 10<sup>−15</sup> (`test_true_parameters_reproduce_the_plant`).
*True parameter convergence* therefore has a concrete meaning here, which it cannot have for the
LSTM models of Approaches A–C. A linear-in-parameters robot model of this kind goes back to
Slotine & Li [20].

### 9.3 Integral concurrent learning: no acceleration needed

Every term of the model has an analytic regressor that is linear in θ:

| Regressor | Equals |
|:---|:---|
| Torque <i>Y</i>(<i>q</i>, <i>q̇</i>, <i>a</i>) θ | <i>Ma</i> + <i>Cq̇</i> + <i>G</i> + <i>F</i> |
| Momentum <i>Y</i><sub><i>mom</i></sub> θ | <i>Mq̇</i> |
| Integrand <i>Y</i><sub><i>int</i></sub> θ | $-\tfrac12\partial_q(\dot q^TM\dot q) + G + F$ |

Because $\frac{d}{dt}(M\dot q) - \frac12\partial_q(\dot q^TM\dot q) = M\ddot q + C\dot q$,
integrating the equations of motion over a window [<i>t</i> − Δ, <i>t</i>] gives the **ICL identity**
(Parikh, Kamalapurkar & Dixon [11]):

$$\underbrace{[Y_{mom}]_{t-\Delta}^{t} + \int_{t-\Delta}^{t}Y_{int}\thinspace d\tau}_{\mathcal Y_j}\ \theta^\ast = \underbrace{\int_{t-\Delta}^{t}Bu\thinspace d\tau}_{b_j}.$$

It needs positions and velocities only. They come from a causal, delayed-centre Savitzky–Golay
smoother [18]: 0.1 s cubic fit, evaluated 50 ms back (`src/concurrent_learning/savitzky_golay.py`).
For velocity its noise gain is 8.5, against about 260 for the second derivative over the same
window, which Approach C needed. The smoother is **model-free**, so windows are valid from the
first 0.35 s, before the observer itself has converged.

The integral uses the trapezoid rule. The input is exact because the plant holds <i>u</i> over each
sample. On the true trajectory the identity holds to 5 × 10<sup>−5</sup>
(`test_icl_identity_holds_on_a_trajectory`).

Windows of Δ = 0.25 s are offered every 50 ms to history stacks of 300 windows, using
C's recording policy (§8.4): a novelty gate, then a swap only if it increases λ<sub>min</sub>
(`src/concurrent_learning/history_stack.py`, generalized to block regressors).

### 9.4 Why the pendulum row needs a different regression

Plain least squares on all rows recovers the cart row exactly, but the pendulum-row scale
collapses: <i>I</i> + <i>m</i><i>l</i><sup>2</sup> comes out as 0.02 instead of 0.129 with the 0.1 s smoother, and 0.003 with a
0.05 s one. Batch fits separate the causes:

| Windows built from | <i>I</i> + <i>m</i><i>l</i><sup>2</sup> | <i>mgl</i> | <i>mgl</i>/(<i>I</i> + <i>m</i><i>l</i><sup>2</sup>) |
|:---|---:|---:|---:|
| True states | 0.1288 | 0.812 | 6.31 (exact) |
| Smoothed, noise-free encoder | 0.1288 | 0.812 | 6.31 |
| Smoothed, noisy encoder, plain LS | 0.0197 | 0.118 | 6.0 |
| Smoothed, noisy encoder, **row-normalized** (fix below) | 0.1299 | 0.788 | 6.07 |

Smoothing is not the problem; noise is. The pendulum row has no input (<i>B</i><sub>2</sub> = 0), so its
equation is **homogeneous**: $\mathcal Y_{2}\theta^\ast = 0$. Least squares with noisy
regressors then shrinks the row towards θ = 0 (errors-in-variables attenuation [19]). Only
the small cart–pendulum coupling term <i>ml</i> cos θ <i>ẍ</i> resists, because <i>ml</i> is pinned by
the cart row. The ratio <i>mgl</i>/(<i>I</i> + <i>m</i><i>l</i><sup>2</sup>) = ω<sup>2</sup> survives; the absolute scale does not. B
showed the same limit: "the learned <i>M̂</i><sub>22</sub> stays wrong while the ratio is right" (§7.9).

**Why noise shrinks the row.** Write the noisy regressors as $\hat{\mathcal Y} = \mathcal Y + E$,
with <i>E</i> zero-mean and covariance Σ<sub><i>E</i></sub>. Least squares on the homogeneous row minimizes

$$\textstyle\sum_j\lVert\hat{\mathcal Y}_{2,j}\theta\rVert^2 \approx \theta^T\big(\mathcal Y_2^T\mathcal Y_2 + N\Sigma_E\big)\theta,$$

so the noise acts as a Tikhonov penalty that pulls the row's parameters towards θ = 0.
Actuated rows escape this because their target $\int Bu$ is non-zero and noise-free. This failure
cannot occur on the fully actuated two-link manipulators used by the published observers this
project builds on ([1], [4], [5]). It is specific to underactuated systems.

**Fix: normalize the homogeneous row so the noisy term becomes the target.** Divide the pendulum
row by its leading coefficient <i>J</i> = [<i>M</i><sub>22</sub>]<sub><i>const</i></sub>. Take the columns it shares with the cart
row (the coupling inertia) from the cart-row estimate φ<sub><i>A</i></sub>. That leaves

$$\kappa\thinspace z + \sum_{c\ \text{own}}\mathcal Y_{2c}\thinspace \psi_c = -\mathcal Y_{2J},\qquad z = \sum_{c\ \text{shared}}\mathcal Y_{2c}\thinspace \phi_{A,c},\quad \kappa = 1/\phi_J,\quad \psi_c = \phi_c/\phi_J.$$

The noisy momentum term $\mathcal Y_{2J} = \Delta\dot\theta$ is now the **target**, and noise in
the target causes no bias. The regressors are built from positions and from <i>ẋ</i>. On this rig
the smoothed <i>ẋ</i> has about 70× less noise (0.001 m/s) than θ̇ (0.09 rad/s). On the
same noisy data this gives <i>I</i> + <i>m</i><i>l</i><sup>2</sup> = 0.1299 (true 0.1288) and <i>mgl</i> = 0.788 (true 0.812).

The CL target φ<sub><i>H</i></sub> has three parts:

- **Cart row:** φ<sub><i>A</i></sub>, from actuated-row least squares on stack A. The target $\int Bu$ carries
  no noise.
- **Pendulum inertia:** φ<sub><i>J</i></sub> = 1/κ.
- **Remaining pendulum-row columns:** φ<sub><i>J</i></sub>ψ, from the normalized regression on stack U.

This construction generalizes to any system: actuated rows use ordinary least squares, and each
unactuated row is normalized by its own diagonal inertia and anchored through its coupling with
the actuated rows. If an unactuated row shares no parameter with the actuated rows, its scale is
unobservable, and the constructor refuses it.

### 9.5 Adaptation law

![PI-ICL pipeline](figures/diagrams/approach_d_pi_icl_pipeline.svg)

**Diagram 11.** The identification pipeline. Encoder data are smoothed to positions and velocities only
(no <i>q̈</i>) and integrated over 0.25 s windows into the ICL identity (§9.3). Windows enter two
history stacks through a novelty and minimum-singular-value test. The actuated row is solved by
ordinary least squares with a noise-free target, and the unactuated row in the normalized form of
§9.4. The combined estimate φ<sub><i>H</i></sub> drives the CL term once the rank gate opens. Projections keep the
inertia positive definite and the friction dissipative. A residual-based detector purges the stacks
after a plant change.

In scaled parameters φ = θ/<i>s</i>, where <i>s</i> holds unit scales derived from the inertia
prior:

$$\dot\phi = \underbrace{-\gamma\thinspace  s\odot Y(\hat q, \hat{\dot q}, \hat\Phi)^T e}_{\text{instantaneous (kinetic metric of B)}} + \underbrace{\gamma_{CL}\thinspace (\phi_H - \phi)}_{\text{integral CL}},\qquad \hat\Phi = \hat M^{-1}(Bu - Y_{rest}\thinspace \theta).$$

- **Instantaneous term.** Since $\partial\hat\Phi/\partial\theta = -\hat M^{-1}Y(\hat q,\hat{\dot q},\hat\Phi)$,
  this term is the gradient of $\tfrac12 e^T\hat M e$. That is B's kinetic metric (§7.5), with
  no Jacobian engine needed.
- **CL term.** This is the Newton (information-normalized) form of the classical CL term:
  $\Gamma_{CL}\sum_j\mathcal Y_j^T(b_j - \mathcal Y_j\phi) = \Gamma_{CL}\Omega(\phi_{LS} - \phi)$
  with Ω normalized away. It is integrated implicitly.
- **Projections**, applied after every step:
  1. $\lVert\phi - \phi_0\rVert \le \bar W$.
  2. <i>d</i><sub><i>v</i></sub>, <i>d</i><sub><i>c</i></sub> ≥ 0.
  3. <i>M</i>(<i>q</i><sub><i>g</i></sub>) ⪰ ε<sub><i>M</i></sub><i>I</i> on a 72-point angle grid. Each iteration projects onto the
     supporting half-space <i>v</i><sup><i>T</i></sup><i>M</i>(<i>q</i><sub><i>g</i></sub>)<i>v</i> ≥ ε<sub><i>M</i></sub> of the most violated constraint.

  All three are Euclidean in φ. Each is onto a convex set containing φ<sup>∗</sup>, so none of
  them can increase $\lVert\phi - \phi^\ast\rVert$.
- **Rank gate.** φ<sub><i>H</i></sub> is used only when every stack holds at least 60 windows and satisfies
  λ<sub>min</sub> ≥ λ̄ = 10<sup>−4</sup>: the rank condition with a margin.

**Change detection.** The detector tests how well the cart-row stack model predicts fresh
windows. It compares an EMA (0.5 s) of the new windows' residuals under φ<sub><i>A</i></sub> with the stack's
in-sample residual. If the ratio stays above 8 for 0.3 s (outside a 3 s refractory period), all
stacks are purged and refill with post-change data. The cart row is used because its target is
noise-free, and because a change that scales <i>m</i> and <i>I</i> together leaves the normalized pendulum
row *invariant* (ω<sup>2</sup> and <i>ml</i>/<i>J</i> unchanged). Observed ratios: at most 4.9 without a change,
13–22 after the step.

**Stability and convergence (sketch).** Let φ̃ = φ<sup>∗</sup> − φ, and let <i>V</i><sub>0</sub> + <i>P</i> be
the filter Lyapunov function of §5 with its RISE term (§5.5, and §7.4 for the kinetic metric).
Between stack updates φ<sub><i>H</i></sub> is constant, and

$$\dot{\tilde\phi} = -\gamma_{CL}\tilde\phi + \gamma_{CL}(\phi^\ast - \phi_H) + \gamma\thinspace  s\odot Y^Te.$$

Take $V = V_0 + P + \tfrac{\beta}{2}\lVert\tilde\phi\rVert^2$. The regressors are bounded on
the compact set kept invariant by the projections, so $\lVert s\odot Y^Te\rVert \le c\lVert e\rVert$
with $\lVert e\rVert \le \lVert\tilde x_1\rVert + \lVert\nu\rVert$. Young's inequality then gives

$$\dot V \le -\tfrac{\alpha}{2}(\lVert\tilde x_1\rVert^2 + \lVert\nu\rVert^2) - \alpha\lVert\eta\rVert^2 - k_r\lVert r\rVert^2 - \tfrac{\beta\gamma_{CL}}{2}\lVert\tilde\phi\rVert^2 + \beta\gamma_{CL}\lVert\phi^\ast - \phi_H\rVert^2,\qquad \beta \le \frac{\alpha\gamma_{CL}}{2\gamma^2c^2}.$$

1. **Ideal case** (φ<sub><i>H</i></sub> = φ<sup>∗</sup>: noise-free windows and a gated, full-rank stack). <i>V̇</i>
   is negative definite in the state and parameter errors together, so by LaSalle–Yoshizawa both
   converge to zero, with no persistence of excitation. <i>V</i> is common to all stack contents, so
   no dwell-time argument is needed. With a noise-free encoder, the test
   `test_identifies_physical_parameters_without_noise_and_detects_a_change` recovers all four
   rigid-body parameters to within 5 % before and after a +50 % step.
2. **Noisy case.** The system is uniformly ultimately bounded, and
   $\limsup\lVert\tilde\phi\rVert \lesssim \lVert\phi^\ast - \phi_H\rVert$. So the parameter
   error ends up about as large as the error of the stack estimate itself. That error is small
   because the normalized regression puts the noise in the target (§9.4), and the rank gate
   λ̄ bounds how much noise it can amplify.

What the sketch does not cover:

- Projection is applied at discrete steps, and the stack estimate φ<sub><i>H</i></sub> changes
  discontinuously when windows are swapped. Both are handled as in Approach C, by the argument
  in item 1 applied at each stack configuration.
- The small errors-in-variables bias that remains on the cart row (ml is attenuated by about 1 %).

### 9.6 Model order: why K = 1

Approach B uses two harmonics. With <i>K</i> = 2, D's batch fit is exact before the step, when the
pendulum falls from upright and sweeps most of the circle. After the step, the pendulum only
swings over θ ∈ [1.66, 4.57]. Over that range the second harmonics are almost
collinear with the first, and noise wrecks the fit:

| Post-step windows (26–50 s), noisy | <i>I</i> + <i>m</i><i>l</i><sup>2</sup> (true 0.193) | <i>mgl</i> (true 1.218) |
|:---|---:|---:|
| <i>K</i> = 2 | 0.936 | 3.15 |
| <i>K</i> = 1 | 0.203 | 1.229 |
| <i>K</i> = 1, with Coulomb terms | 0.204 | 1.231 |

<i>K</i> = 1 is exactly what a rigid pendulum needs, so it is the default. The Coulomb terms are kept
(`coulomb=True`): the simulation has no Coulomb friction, but a lab rig does, and they cost only
conditioning. **Identifiability, not capacity, limits structured models under partial excitation.**
Extra harmonics make sense only when the data sweep the configuration space.

### 9.7 Validation

`experiments/run_d_validation.py`. The scenario, trajectory, normalization, B and A runs, and all
metric definitions are imported unchanged from `experiments/run_pilstm_validation.py` (§7.8).

![Parameter tracking](figures/approach_d/parameter_tracking.png)

**Figure 16.** Seed 0. D's physical reading of its parameters (green) against the truth (black), for
the four rigid-body quantities <i>M</i> + <i>m</i>, <i>ml</i>, <i>I</i> + <i>m</i><i>l</i><sup>2</sup> and <i>mgl</i>. For comparison: B's <i>M̂</i><sub>11</sub>
and <i>M̂</i><sub>22</sub> at <i>q̂</i> (red), and D with concurrent learning off (yellow). The dotted line
marks the purge 0.4 s after the step.

> **What it shows.** For the first 3 s D stays at its prior. Once its rank gate opens it jumps
> almost onto the truth: <i>M</i> + <i>m</i> and <i>ml</i> exactly, <i>I</i> + <i>m</i><i>l</i><sup>2</sup> near 0.12 against 0.129, and <i>mgl</i>
> near 0.78 against 0.81. After the mass step at 25 s, the detector purges the stack. About 4 s
> later D jumps to the new values: <i>M</i> + <i>m</i> and <i>ml</i> exactly again, <i>I</i> + <i>m</i><i>l</i><sup>2</sup> and <i>mgl</i> within
> 5–15 %. B's inertia entries oscillate with the swing and never approach the truth, and D with
> CL off creeps slowly in the wrong place.
>
> **What it means.** D actually *identifies* the rig: its parameters become the physical masses
> and lengths, and it re-identifies them after the plant changes. The cart-side quantities come
> out almost exactly. The pendulum-side ones are looser, because they are seen only through the
> weak coupling with the cart.

![Rank condition](figures/approach_d/rank_condition.png)

**Figure 17.** Seed 0. Top: the information (λ<sub>min</sub>) in the actuated stack and in the
normalized pendulum-row regression, against the CL gate λ̄ (dashed). Bottom: number of
windows stored.

> **What it shows.** Both curves cross the gate about 3 s after the start, keep rising to about
> 10⁻³, collapse to zero at the purge just after 25 s, and cross the gate again about 3 s later.
> The stack fills linearly to its 300-window capacity by about 15 s, empties at the purge, and
> refills by about 41 s.
>
> **What it means.** D waits until its stored data are rich enough before trusting them. That
> takes about 3 s, after the start and after every detected change, which is why D's start-up
> is slower than B's.

**Identification (5 seeds, median [min, max] relative error of D's physical parameters):**

| | M+m | ml | I+ml² | mgl |
|:---|:---:|:---:|:---:|:---:|
| @ 25 s (before the step) | 0.0 % [0.0, 0.2] | 0.3 % [0.1, 0.7] | 6.3 % [2.2, 8.6] | 6.7 % [2.5, 8.5] |
| @ 50 s (after the step) | 0.2 % [0.0, 0.5] | 0.9 % [0.6, 1.7] | 8.0 % [6.2, 27.3] | 4.3 % [2.5, 23.4] |
| D with CL off, @ 50 s | 23 % | 63 % | 26 % | 46 % |

![Velocity error](figures/approach_d/velocity_error.png)

**Figure 18.** Seed 0. 0.5 s RMS velocity error of A, B and D over the whole run. Top: cart. Bottom:
pendulum. Log scale; the mass step is at 25 s.

> **What it shows.** From about 5 s on, D (green) has the lowest error in both channels: about
> 0.002 m/s on the cart and 0.015 rad/s on the pendulum. B reaches the same level only after 12–20
> s, and A stays higher until the end. In the first 5 s D's pendulum error peaks highest. After
> the step all three are close on the pendulum, with D and B lowest.
>
> **What it means.** Once its gate opens, D's exact model gives the best velocity estimate. The
> cost is the start-up, before any stored data can be trusted.

**Frozen models released from rest** (u = 0, true post-shift rigid body, seed 0; B's protocol of
§7.8.3):

| | θ RMSE over 10 s | True-energy drift | Learned-energy drift |
|:---|---:|---:|---:|
| A | 0.613 rad | 0.546 J | — |
| B | 0.070 rad | 0.008 J | 0 (structural) |
| **D** | **0.070 rad** | 0.017 J | 0 (structural) |

The swing carries about 0.56 J. D's twin is as accurate as B's. Its slightly larger drift in
true energy reflects its 4–8 % error in <i>I</i> + <i>m</i><i>l</i><sup>2</sup> and <i>mgl</i>.

![Free swing](figures/approach_d/free_swing.png)

**Figure 19.** Seed 0. The models frozen at 50 s, released from rest at θ = π − 1 with no
input, against the true post-shift pendulum.

> **What it shows.** B (red) and D (green) both swing with the right amplitude and nearly the
> right frequency for 10 s; by the end D runs slightly ahead of the truth and B slightly behind.
> A (blue) swings with the wrong amplitude and frequency from the first cycle.
>
> **What it means.** D's identified model is as good a simulator as B's. The small phase drift
> comes from the few-percent error in <i>mgl</i>/(<i>I</i> + <i>m</i><i>l</i><sup>2</sup>), which sets the swing frequency.

### 9.8 What D does not do better

- **The initial transient.** The peak θ̇ error in 0–2 s is 0.53 rad/s, against 0.46 for B and
  0.44 for A. D starts from B's prior with a small instantaneous gain (γ = 2), and its
  stacks need about 3 s of windows before the gate opens. Larger instantaneous gains made the
  instantaneous law fight the CL target (at γ = 20 the pre-shift θ̇ RMSE rose to 0.5 rad/s),
  so the transient is the trade-off made. Approach E removes this conflict (§10.3).
- **Re-identification delay.** After a detected change, CL waits about 3 s for new data. During
  that time the old parameters stay active, and the velocity estimate is still good (post-shift
  RMSE 0.018).
- **Small swings.** When the pendulum only swings near the hanging position (scenarios S1 and S3
  of §11), D's pendulum-row scale runs away and its velocity error is the worst of B, D and E.
  The cause and the fix are in §10.2.
- **Structure assumptions.** D assumes more structure than B: a linear-in-parameters
  Euler–Lagrange model with known joint types and input matrix. It cannot learn effects outside
  that family. B's friction LSTM, for example, is replaced by viscous plus Coulomb terms.
- **Non-smooth events.** Bumper impacts are not Euler–Lagrange dynamics. In a test variant where
  the cart hits the track end, the detector flags the impact as a change, and the estimates made
  from impact data are wrong until the next purge. Real use should gate windows on track contact.

### 9.9 Configuration

Defaults of `PIICLObserverConfig`:

| Parameter | Default | Role |
|:---|:---:|:---|
| `harmonics`, `coulomb` | 1, True | Model order (§9.6) |
| `inertia_init`, `eps_M` | (2, 0.2), 0.05 | Prior <i>M</i> = diag (as B); positive-definiteness margin (E on the rig: 0.02, §12.5.4) |
| `gravity_scale` | 5 1/s² | Assumed ω² that scales the gravity parameters; on the rig D takes it from the measured frequency (30, §12.5.4), while E learns it (`gravity_scale_auto`, §10.8) |
| `constant_force`, `command_sign_force`, `command_sign_eps` | False, False, 0.05 N | Optional rig terms of §9.2: constant cart force, force along the command; on in the rig evaluation |
| `initial_damping`, `initial_coulomb`, `initial_constant_force`, `initial_command_force` | None, None, 0, 0 | Starting values of the friction and force terms (default zero); set by a rig calibration (§12.5.5) |
| `alpha, k_r, k_s` | 4, 8, 0.2 | Filter gains of §5, unchanged |
| `gamma_inst` | 2 | Instantaneous gain (scaled parameters) |
| `gamma_cl` | 2 1/s | Rate of the pull towards φ<sub><i>H</i></sub> (implicit step) |
| `icl_window`, `record_interval` | 0.25 s, 50 ms | ICL window Δ; candidate spacing |
| `stack_capacity`, `cl_min_windows`, `lambda_bar` | 300, 60, 1e-4 | Stack size; rank gate |
| `sg_window`, `sg_order` | 0.1 s, 3 | Model-free smoother |
| `detect_ratio`, `detect_tau`, `detect_hold`, `detect_refractory` | 8, 0.5 s, 0.3 s, 3 s | Change detector (`detect_changes`; off in the rig evaluation, §12.5.4) |

**How these were chosen.** The defaults came from a handful of design runs on seed 0 of this
scenario: stack size 60/150/300, instantaneous gain 0/2/5/20, detector ratio 3/8/10, harmonics
1/2. The 5-seed results above use noise seeds 42–46, so seed 0 (noise seed 42) was also used for
design.

### 9.10 What D resolves

D removes the two limitations that stopped B and C from identifying the rig:

1. **B's scale collapse**, removed by normalizing the homogeneous pendulum row (§9.4).
2. **C's rank deficit and acceleration proxy.**
   - C's rank condition could only be imposed on 32 of 1440 parameters. D's linear
     parametrization makes it attainable on all 15.
   - C's second-derivative proxy had noise gain ≈ 26.9σ and about 10 % RMS error on θ̈. The ICL
     identity (§9.3) needs no acceleration at all.

The costs are listed in §9.8: a larger initial transient; loose pendulum parameters when the
excitation stays near the hanging equilibrium; and a model class that cannot represent effects
outside the linear Euler–Lagrange family.

---

## 10. Approach E: hybrid of B and D

The first round of the shared benchmark (§11) left two approaches ahead of the rest, each with a
gap:

- **Approach B** (physics-informed LSTM) was the most reliable velocity estimator, but it never
  identified the true inertia: 16 % error.
- **Approach D** (linear Euler–Lagrange model with integral concurrent learning) identified the
  rig almost exactly when the data were rich. It was the worst on θ̇ when the pendulum
  only made small swings, and it had the largest start-up error.

Approach E combines them. It keeps D's model and D's integral concurrent learning, and it learns
the way B does wherever the recorded data are too weak to identify a parameter. Three changes to D
make this work:

1. **Own-coordinate inertia freeze** (§10.2). A joint's diagonal inertia does not depend on its own
   angle. Fixing those coefficients at zero removes a degenerate solution that made D's
   pendulum-row scale run away on small swings.
2. **Information-weighted blend** (§10.3). Each direction of parameter space goes to integral
   concurrent learning in proportion to the information the stacks hold about it, and to B's
   instantaneous kinetic-metric law for the rest.
3. **No all-or-nothing rank gate.** The blend replaces D's eigenvalue threshold.

Results on the three benchmark scenarios, medians over 5 seeds (§10.6, §11):

- **Velocity estimation.** E has the lowest steady-state error in all three scenarios. The margin
  over B is 6–13 %; over D it is 7 % on the swing-through and 40–70 % on the other two.
- **Identification.** E identifies the inertia matrix to 0.2–0.3 % in every scenario, including
  the hanging ones where D was off by 4–10 %.
- **Start-up.** On the swing-through, the peak error falls from 0.53 (D) and 0.46 (B) to 0.38 rad/s.
- **Where E is not best.** In the first 5 s of the two hanging scenarios, B is still ahead
  (0.053 vs 0.070 and 0.043 vs 0.058 rad/s). See §10.7.

![Observer block diagram, Approach E](figures/diagrams/approach_e_observer_block_diagram.svg)

**Diagram 12.** Block diagram of the hybrid observer. The filter, the feedback χ and the robust
term are those of §5. The model is D's linear-in-parameters Euler–Lagrange model. The adaptation
block blends the two laws (Diagram 13, §10.3).

### 10.1 What comes from each parent

| Ingredient | From | Role in E |
|:---|:---:|:---|
| Auxiliary filter, feedback χ, robust term | A | Unchanged (§5) |
| Linear-in-parameters Euler–Lagrange model | D | The acceleration model; the true rig is one parameter point |
| Integral concurrent learning: windows, two stacks, row normalization, change detector | D | Identifies every direction the recorded data excite |
| Instantaneous law in the kinetic-energy metric | B | Learns the remaining directions from the current error, at B-like gain |
| Dissipative friction LSTM | B | Optional residual, off by default (§10.4) |
| Own-coordinate inertia freeze, information-weighted blend | new | §10.2, §10.3 |

The model is D's (`src/observers/el_linear_model.py`):

$$M(q)\ddot q + C(q,\dot q)\dot q + G(q) + F(\dot q) = Bu,\qquad \hat\Phi = \hat M^{-1}\big(Bu - Y_{rest}(\hat q,\hat{\dot q})\thinspace \hat\theta - F_{res}\big),$$

with features ρ(<i>q</i>) = [1, cos θ, sin θ], 15 parameters of which 13 are free (§10.2), and
<i>F</i><sub><i>res</i></sub> = 0 unless the residual is enabled.

### 10.2 Why D fails on small swings, and the own-coordinate inertia freeze

D normalizes the unactuated pendulum row by its leading inertia coefficient <i>J</i>, the constant
part of <i>M</i><sub>22</sub>, to stop noise from shrinking the row (§9.4). That normalization
assumes the other terms of the row cannot imitate <i>J</i>. With the feature cos θ in <i>M</i><sub>22</sub>,
they can. When the pendulum stays near θ = π,

$$M_{22}(\theta) = J + c_1\cos\theta \approx J - c_1,$$

so the choice <i>c</i><sub>1</sub> ≈ <i>J</i> makes the pendulum's inertia vanish along the whole trajectory. The
homogeneous row is then satisfied trivially, and <i>J</i> is free to take any value. The regression
finds exactly this solution:

| Hanging scenario, 50 s (seed 0) | <i>J</i> (reported as <i>I</i> + <i>m</i><i>l</i><sup>2</sup>; true 0.129) | <i>mgl</i> (true 0.812) |
|:---|---:|---:|
| D | 2.97 | 0.62 |
| E | 0.124 | 0.771 |

This is the scale collapse of §9.4 again, entering through the features instead of the noise.
The data do not excite the direction that separates <i>J</i> from <i>c</i><sub>1</sub>, yet the direction is not
"weak" in the eigenvalue sense, because it is aligned with the regression target. A rank gate
cannot catch it.

**The fix is a physical fact.** The diagonal inertia <i>M</i><sub><i>ii</i></sub> of a joint in a serial chain is the
inertia of everything outboard of that joint about its axis. It depends on the outboard joint
coordinates, never on <i>q</i><sub><i>i</i></sub> itself. For the rig, <i>M</i><sub>22</sub> = <i>I</i> + <i>m</i><i>l</i><sup>2</sup> is a constant. E therefore
fixes at zero every feature coefficient of <i>M</i><sub><i>ii</i></sub> that depends on <i>q</i><sub><i>i</i></sub>:

- on the rig these are the cos θ and sin θ coefficients of <i>M</i><sub>22</sub>, leaving 13 free
  parameters;
- the frozen parameters enter no stack and receive no gradient;
- the true rig is still inside the model class (`test_own_coordinate_inertia_is_frozen`).

The freeze applies to any serial chain. It would be wrong for a mechanism whose joint inertia
does depend on its own coordinate, such as a closed kinematic loop.

### 10.3 Information-weighted blend of the two adaptation laws

![Blend of the two laws](figures/diagrams/approach_e_blend_flow.svg)

**Diagram 13.** How one adaptation step is formed. The stacks supply the information matrix Ω.
It splits parameter space into identified directions, which integral concurrent learning moves
towards the stack solution, and weak directions, which the instantaneous law moves along the
current error. The two shares always add up to the identity.

**The two laws.** For a stack with information matrix $\Omega = \sum_j \mathcal Y_j^T\mathcal Y_j$
and cross term $c = \sum_j \mathcal Y_j^T b_j$ (so that Ωφ<sup>∗</sup> = <i>c</i> for exact windows):

- D pulls φ to the least-squares solution at the same rate in every direction:
  φ̇ = γ<sub><i>CL</i></sub>(φ<sub><i>LS</i></sub> − φ). This Newton form divides by the eigenvalues of
  Ω, so it amplifies noise in weakly excited directions, and it must sit behind a rank gate.
- B descends the instantaneous error: φ̇ = −γ <i>g</i>, with <i>g</i> = <i>s</i> ⊙ <i>Y</i><sup><i>T</i></sup><i>e</i> the gradient
  of the kinetic metric $\tfrac12 e^T\hat Me$. It needs no identifiability, but it only makes the
  model right along the current trajectory.

**The blend.** With a damping constant λ &gt; 0, define

$$W_s = \Omega(\Omega + \lambda I)^{-1},\qquad W_w = \lambda(\Omega + \lambda I)^{-1} = I - W_s.$$

<i>W</i><sub><i>s</i></sub> and <i>W</i><sub><i>w</i></sub> share the eigenvectors of Ω. In a direction with eigenvalue μ their
gains are μ/(μ + λ) and λ/(μ + λ). The adaptation law is

$$\dot\phi = \underbrace{-\gamma\thinspace W_w\thinspace g}_{\text{instantaneous (B), weak directions}} + \underbrace{\gamma_{CL}\thinspace W_s(\phi_{LS} - \phi)}_{\text{integral CL (D), identified directions}},\qquad W_s(\phi_{LS} - \phi) = (\Omega + \lambda I)^{-1}(c - \Omega\phi).$$

- **Identified directions** (μ ≫ λ) follow D. The instantaneous law is switched off
  there, so it cannot fight the stack estimate.
- **Weak directions** (μ ≪ λ) follow B. Integral CL does not move them, so noise in
  the stack is not amplified.
- **No gate is needed.** The right-hand form is defined for a singular Ω, and it has no
  component along its null space (`test_damped_step_leaves_unexcited_directions_to_the_instantaneous_law`).
- **The instantaneous gain can be large.** D had to keep γ = 2, because a larger gain fought
  the stack target. With the two laws acting on complementary directions, E runs γ = 20.
  Before the stacks hold enough windows, <i>W</i><sub><i>w</i></sub> = <i>I</i> and E is a pure instantaneous learner. That is
  what shortens the start-up transient.

**Unactuated rows.** The pendulum row is solved in D's normalized coordinates
$(\kappa, \psi) = (1/\phi_J,\ \phi_c/\phi_J)$. E applies the same damped step there, with the
coupling columns taken from the current φ, and maps the weak-direction projector back to
φ through the Jacobian of $(\kappa,\psi)\mapsto\phi$.

**Choice of λ.** On the rig the stack eigenvalues separate into two groups. On small
swings, three directions per stack sit at 10<sup>−2</sup> or below and the rest at 10<sup>−1</sup> or above.
On the swing-through, nearly all are above 10<sup>−1</sup>. The default λ = 0.01 sits at the
boundary. Values from 0.005 to 0.03 give the same steady-state error to within 1 %.

![Information weights](figures/approach_e/information_weights.png)

**Figure 20.** Seed 0. Each horizontal band is one eigen-direction of a stack (pendulum row above,
cart row below, weakest at the bottom of each). The colour is the share μ/(μ + λ) of
that direction given to integral concurrent learning: dark blue = identified from stored data,
light grey = left to the instantaneous law. Left: hanging (small swings). Right: swing-through
with the mass step.

> **What it shows.** Nothing is drawn for the first 3–4 s, before the stacks hold enough windows:
> E is then a pure instantaneous learner. On small swings (left), the top bands turn dark, but the
> two weakest pendulum directions and the three weakest cart directions stay light or mid-blue for
> the whole run. On the swing-through (right), almost every band turns dark within seconds, and only
> the single weakest direction of each stack stays light. The white gap after 25 s is the stack
> purge after the detected mass change; the bands refill a few seconds later.
>
> **What it means.** E decides, direction by direction, how much to trust its stored data. With
> rich data it behaves like D; with poor data it falls back on B's learning law for exactly the
> directions the data cannot resolve. No hand-set threshold is involved.

### 10.4 Optional residual: B's dissipative friction LSTM

`residual=True` adds B's friction block (§7.3.3) to the model:

$$F_{res} = \mathrm{diag}(d)\thinspace \hat{\dot q},\qquad d_i = d^0_i\thinspace \mathrm{softplus}(\phi_{F,i} - 3) \ge 0,$$

where φ<sub><i>F</i></sub> is the readout of an 8-cell continuous-time LSTM on the estimated velocities. It is
adapted by the instantaneous law in the kinetic metric. It can only dissipate
(`test_frozen_parameters_stay_zero_and_residual_dissipates`), so the model stays passive.

It is **off by default**. In every scenario tested, its effect is within the seed-to-seed spread
(§10.6.2). The simulated rig has only viscous friction, which the linear model already represents
exactly, so the residual has nothing to learn. It is kept for hardware, where friction depends on
history. On the real rig (§12.5.4, "Friction on the rig"), it learned 1–2 % of the cart's Coulomb
friction. It lowered the free-swing error by 17–27 % through a pendulum torque 10–30 times the real
damping, and it made the driven runs and held-out predictions worse, so it stays off there too. Two
limits should be kept in mind when it is enabled:

- the integral-CL windows do not include <i>F</i><sub><i>res</i></sub>, so the stack estimate treats it as unmodelled;
- it starts as a small extra damping, 0.049 <i>d</i><sub><i>i</i></sub><sup>0</sup>.

### 10.5 Stability and convergence (sketch)

Let <i>V</i><sub>0</sub> + <i>P</i> be the filter Lyapunov function of §5 with its RISE term, and
φ̃ = φ<sup>∗</sup> − φ. For exact windows, <i>c</i> = Ωφ<sup>∗</sup>, and between stack
updates

$$\dot{\tilde\phi} = -\gamma_{CL}\thinspace W_s\thinspace \tilde\phi + \gamma\thinspace W_w\thinspace g.$$

<i>W</i><sub><i>s</i></sub> is symmetric positive semidefinite, with smallest eigenvalue
$\underline\mu/(\underline\mu + \lambda)$ on the span of the identified directions, and
$\lVert W_w\rVert \le 1$. With $V = V_0 + P + \tfrac{\beta}{2}\lVert\tilde\phi\rVert^2$,
$\lVert g\rVert \le c_g\lVert e\rVert$ on the compact set kept invariant by the projections, and
Young's inequality:

$$\dot V \le -\tfrac{\alpha}{2}\big(\lVert\tilde x_1\rVert^2 + \lVert\nu\rVert^2\big) - \alpha\lVert\eta\rVert^2 - k_r\lVert r\rVert^2 - \beta\gamma_{CL}\thinspace \tilde\phi^TW_s\tilde\phi + \beta\gamma c_g\lVert\tilde\phi\rVert\lVert e\rVert.$$

- **State errors.** Asymptotic convergence is guaranteed if <i>k</i><sub><i>s</i></sub> ≥ ζ<sub>1</sub> + ζ<sub>2</sub> + ζ<sub>3</sub>/α, not the
  max bound of §5.5: <i>V</i> uses the unweighted ‖φ̃‖<sup>2</sup> term, which cannot cancel the
  α<i>e</i><sup><i>T</i></sup><i>N</i><sub>3</sub> term of Lemma 1, so <i>k</i><sub><i>s</i></sub> must dominate it as well. All experiments use
  <i>k</i><sub><i>s</i></sub> = 0.2, in the uniform ultimate boundedness (UUB) regime.
- **Identified directions.** The component of φ̃ in the range of <i>W</i><sub><i>s</i></sub> converges, to
  zero for exact windows and to a neighbourhood set by the stack error under noise. This is D's
  result, restricted to the directions the data support.
- **Weak directions.** No convergence is claimed. φ̃ stays bounded by the projection, as
  in B.

What the sketch does not cover:

- the blend in the normalized coordinates (κ, ψ) of the unactuated rows, where the
  projector is mapped through a state-dependent Jacobian;
- the jumps of Ω when windows are swapped or purged;
- the discrete-time projection.

### 10.6 Validation

`python experiments/run_e_validation.py --seeds 5` (about 20 min). The three scenarios are the
home scenarios of A, B and C, so E is tested where each parent is strong and where it is weak.
They are the shared benchmark's S1, S2 and S3 (§11.1), called here *hanging*, *swing-through*
and *weak*. Each seed changes the noise realization and the initialization. B and D run with their
defaults. No run diverged, and the cart never reached a bumper.

#### 10.6.1 Velocity estimation

Steady-state θ̇ RMSE [rad/s], median [min, max] over 5 seeds:

| Scenario | B | D | **E** |
|:---|:---|:---|:---|
| hanging (S1) | 0.0094 [0.0093, 0.0105] | 0.0295 [0.0289, 0.0312] | **0.0088** [0.0085, 0.0094] |
| swing-through (S2) | 0.0202 [0.0199, 0.0225] | 0.0187 [0.0174, 0.0196] | **0.0175** [0.0168, 0.0187] |
| weak (S3) | 0.0094 [0.0085, 0.0103] | 0.0148 [0.0142, 0.0232] | **0.0088** [0.0081, 0.0096] |

Steady <i>ẋ</i> RMSE and online θ̈ model NMSE in steady state, median over 5 seeds:

| Median over 5 seeds | Scenario | B | D | **E** |
|:---|:---|---:|---:|---:|
| Steady <i>ẋ</i> RMSE [m/s] | hanging (S1) | 0.00180 | 0.00187 | **0.00178** |
| | swing-through (S2) | 0.00253 | 0.00179 | **0.00173** |
| | weak (S3) | 0.00183 | 0.00181 | **0.00175** |
| Online θ̈ model NMSE | hanging (S1) | 0.0026 | 0.168 | **0.0005** |
| | swing-through (S2) | 0.0010 | 0.0005 | **0.00002** |
| | weak (S3) | **0.0004** | 0.271 | 0.0017 |

The start-up errors (RMSE over 0.1–5 s, peak over 0.1–2 s) and the post-step RMSE of B, D and E
are in §11.3, next to the other approaches.

![Velocity error](figures/approach_e/velocity_error.png)

**Figure 21.** Seed 0. 0.5 s RMS pendulum-velocity error of B, D and E on the three scenarios (log
scale).

> **What it shows.** On the hanging scenario (left), D's error (yellow) returns in bursts of
> 0.05–0.1 rad/s around 8–15 s, 25–28 s and 37–40 s, while B and E stay near 0.01. On the
> swing-through (middle), E (purple) reaches about 0.02 within 5 s; B oscillates above 0.05 until
> about 15 s. On the weak input (right), D decays slowly from 0.03 to 0.01, while B and E are near
> 0.01 from 10 s on.
>
> **What it means.** E combines the best of both parents: it does not suffer D's bursts on small
> swings, where D's mis-scaled model fits only part of the swing, and it settles faster than B
> on the large swing. On small swings B and E end up at the same level.

- **Steady state.** E has the lowest median in every scenario. Its seed range overlaps that of the
  next-best approach each time, so the margin over B, and over D on the swing-through, is small.
  The margin over D on the two small-swing scenarios is not: the ranges are far apart.
- **Plant change.** E detects the mass step in every seed (one stack purge each) and recovers as
  D does.
- **Start-up.** E improves on D everywhere, and on B where the motion is large. On the two
  small-swing scenarios B remains better in the first 5 s (§10.7).

#### 10.6.2 Identification and ablations

Relative error of the physical parameters read from the model at the end of the run, median
[min, max] over 5 seeds.

| | Scenario | D | **E** |
|:---|:---|:---|:---|
| <i>I</i> + <i>m</i><i>l</i><sup>2</sup> | hanging | 2200 % | **4.0 %** [0.6, 8.9] |
| | swing-through | 7.9 % [6.2, 27.3] | **4.4 %** [0.9, 16.4] |
| | weak | 2260 % | **1.8 %** [0.4, 6.5] |
| <i>mgl</i> | hanging | 19 % | **3.6 %** [0.4, 8.8] |
| | swing-through | 4.2 % | 4.3 % [1.0, 16.3] |
| | weak | 15 % | **3.1 %** [1.0, 6.6] |
| <i>M</i> + <i>m</i> | hanging | 8.6 % | **2.1 %** |
| | swing-through | 0.2 % | 0.2 % |
| | weak | 0.7 % | 0.7 % |
| Inertia matrix $\lVert\hat M(q) - M(q)\rVert/\lVert M(q)\rVert$, steady | hanging | 10.4 % | **0.23 %** |
| | swing-through | 0.59 % | **0.26 %** |
| | weak | 3.8 % | **0.23 %** |

![Parameter tracking](figures/approach_e/parameter_tracking.png)

**Figure 22.** Seed 0. The four physical parameters read from D (yellow) and E (purple) against the
truth (dashed). Top row: hanging scenario. Bottom row: swing-through with the mass step at 25 s.

> **What it shows.** On the hanging scenario, D's <i>I</i> + <i>m</i><i>l</i><sup>2</sup> shoots off the top of the axes at
> about 5 s and never returns, and its <i>mgl</i> settles near 0.62 against 0.81. E's <i>M</i> + <i>m</i>,
> <i>I</i> + <i>m</i><i>l</i><sup>2</sup> and <i>mgl</i> settle close to the truth within about 10 s. Both read <i>ml</i> wrongly
> on the hanging scenario (E about 0.10, D about 0.05, truth 0.083). On the swing-through both
> follow the mass step after the stack purge, and E sits closer to the new <i>I</i> + <i>m</i><i>l</i><sup>2</sup>.
>
> **What it means.** The own-coordinate freeze stops the runaway that broke D on small swings,
> so E identifies the rig from small swings too. The <i>ml</i> reading cannot be identified from small
> swings at all (explained below), but the inertia matrix as a whole is still right to 0.2 %.

**The coupling inertia <i>ml</i> on small swings.** <i>M</i><sub>12</sub> = <i>c</i><sub>0</sub> + <i>ml</i> cos θ, and near
θ = π the data fix only <i>c</i><sub>0</sub> − <i>ml</i>. The reading of <i>ml</i> is then off by 31–36 % for both D
and E, while <i>M</i><sub>12</sub> itself, and with it the whole inertia matrix, is right to 0.2 %. This split
is not identifiable from small swings. On the swing-through, <i>ml</i> is within 1 %.

**Ablations.** Median over 5 seeds.

| Variant | Steady θ̇: hanging | swing | weak | θ̇ RMSE 0.1–5 s, swing | Peak, swing | <i>I</i> + <i>m</i><i>l</i><sup>2</sup> error, hanging |
|:---|---:|---:|---:|---:|---:|---:|
| **E** | 0.0088 | 0.0175 | 0.0088 | 0.105 | 0.381 | 4.0 % |
| E, no freeze | 0.0452 | 0.0192 | 0.0111 | 0.120 | 0.251 | 2200 % |
| E, no blend (D's law and gate) | 0.0089 | 0.0174 | 0.0088 | 0.189 | 0.553 | 4.0 % |
| E + residual | 0.0088 | 0.0166 | 0.0088 | 0.104 | 0.379 | 4.0 % |

- **The freeze is what fixes small swings.** Without it the hanging error is five times larger and
  the inertia scale runs away, as in D.
- **The blend is what fixes the start-up.** Without it the steady state is unchanged, and the
  swing-through transient returns to D's level.
- **The freeze raises the start-up peak on the swing-through** (0.38 against 0.25 without it).
  The frozen model has less freedom to follow the first fall of the pendulum. The steady-state
  and identification gains outweigh this, but it is a real cost.
- **The residual does not matter here.** Its largest effect, 0.0166 against 0.0175 on the
  swing-through, is inside the seed ranges ([0.0158, 0.0178] against [0.0168, 0.0187]).

### 10.7 What E does not do better

- **Start-up on small swings.** B's θ̇ error over the first 5 s is lower on the hanging
  and weak scenarios (0.053 vs 0.070, 0.043 vs 0.058 rad/s). E's instantaneous gain is limited by
  the swing-through, and the peak in the first 2 s is set by the unlearned gravity term for every
  approach.
- **Gain margin.** γ = 20 is the default. On the swing-through, γ = 30 is slightly
  better, γ = 60 doubles the start-up peak, and γ = 120 diverges at 2 s. The margin
  to instability is about a factor of 3.
- **Tuning data.** γ and λ were chosen on seed 0 of these three scenarios, which is
  also one of the five evaluation seeds. The numbers above are a validation result. The held-out
  inputs of the shared benchmark (§11.4) are the independent test.
- **Unmodelled friction.** The residual could not be shown to help. A clean test of cart-side
  friction outside the viscous family could not be built in open loop either: any such friction
  cancels the drift-compensating start velocity, and the cart reaches a bumper. On the real rig's
  Coulomb friction it did not help either (§12.5.4).
- **Structure assumptions.** As in D, the model is a linear-in-parameters Euler–Lagrange system
  with known joint types and input matrix. The freeze adds the serial-chain assumption of §10.2.
- **Simulation only**, with the actuator dead-zone and stiction off, as in every approach.

### 10.8 Configuration

Defaults of `HybridObserverConfig`. Fields not listed are D's (`PIICLObserverConfig`, §9.9),
unchanged.

| Parameter | Default | Role |
|:---|:---:|:---|
| `gamma_inst` | 20 | Instantaneous gain γ; acts on weak directions only (D: 2). Scaled by 5/`gravity_scale` when the gravity scale is set (3.3 on the rig) |
| `lambda_damp` | 0.01 | λ: eigenvalue separating identified from weak directions |
| `leakage` | 0 1/s | σ: pull of the cart inertia towards its prior in the weak directions only (σ-modification); 1 on the rig, where the cart is unexcited in half the runs (§12.5.4) |
| `blend` | True | False restores D's Newton CL behind its rank gate |
| `freeze_own_inertia` | True | <i>M</i><sub><i>ii</i></sub> independent of <i>q</i><sub><i>i</i></sub> (§10.2) |
| `coupling_from_unactuated` | False | The coupling's shape from the pendulum's own stack, its scale from the cart's, once the pendulum stack pins it (§12.5.4); on for the rig |
| `coupling_min_information` | None | Information along the coupling the pendulum stack needs before the option above takes over (None: `lambda_damp`) |
| `gravity_scale_auto` | False | Learn `gravity_scale` online from the pendulum stack: re-set when its ω² leaves ±20 % of the current scale and has held within 10 % for 2 s (`gravity_scale_band`, `gravity_scale_hold`); at the first re-set the parameters restart from the prior and are re-learned from the stacks (`gravity_scale_restart`); on for the rig. Needs `freeze_own_inertia` (D cannot use it) |
| `gamma_cl` | 2 1/s | Rate of the integral-CL pull (as D) |
| `cl_min_windows` | 60 | Windows a stack needs before it is used (as D) |
| `residual` | False | B's friction LSTM as a dissipative residual (§10.4) |
| `residual_hidden`, `residual_offset` | 8, −3 | Residual LSTM width; softplus offset (as B) |
| `gamma_res_gates`, `gamma_res_out`, `w_bar_res` | 5, 20, 20 | Residual adaptation gains and bound (as B) |

With `blend=False` and `freeze_own_inertia=False` the observer reproduces Approach D exactly
(`test_no_blend_no_freeze_reduces_to_approach_d`).

### 10.9 Normalizing the instantaneous law (gain_norm)

The instantaneous law's loop gain on the estimate is γ<i>M̂</i><sup>−1</sup><i>Y</i><i>S</i><sup>2</sup><i>Y</i><sup><i>T</i></sup>.
It grows with 1/(learned inertia) and with the gravity scale, about 40× for the rig-trained E, which is
why E diverges when it restarts from trained parameters with an emptied memory (§12.6.4). The option
`gain_norm` (default `"none"`: the law as above, used for every result in this README) changes that:

- **`"inertia"`:** weights the error by <i>M</i><sub>0</sub><sup>−1</sup><i>M̂</i> (<i>M</i><sub>0</sub> the prior's inertia), so the loop gain no
  longer depends on the learned inertia. It is identical at the prior.
- **`"scale"`, `"both"`:** also make the physical step independent of the gravity scale. Not recommended:
  after the scale moves from 5 to 30 they also enlarge the steps on the other parameters 6×, and they
  degrade the free swings, the swing-ups and the closed loops.

**`gain_norm="inertia"` is the recommended setting for any online learning.** Measured with
`experiments/run_e_gain_norm.py` (results in `results/e_gain_norm/`, where it is variant `b`), it needs
no warm-up or hold:

- **Divergences:** 24 → 0 of 24 when E restarts from trained parameters with an emptied memory, and
  2 → 0 of 12 from the prior (run11). None with the training memory kept, as before.
- **Costs:** simulation S2's start-up θ̇ RMSE +7 % (0.105 → 0.113 rad/s; its <i>ẋ</i> start-up +16–41 %), and
  θ̇ RMSE +2–5 % on run10 from the prior.
- **Gain:** while E learns the swing-ups from scratch, its θ̇ error up to the catch drops from
  1.35–1.38 to 0.23–0.24 rad/s.
- **Frozen at the catch:** the original E's model is poor (held-out 0.5 s θ NMSE 0.87–0.92, 0 of 12
  balanced after the taps), while the inertia-normalised E's is the most robust tested (17 of 24
  balanced at 11 N/V, 10 of 12 after the taps; `results/swingup_training_catch/`).

---

## 11. Shared benchmark: all approaches side by side

Each approach was first validated on its own scenario (§6.7, §7.8, §8.8–§8.9, §9.7, §10.6), so
those numbers cannot be compared directly. The shared benchmark runs all five approaches on every
approach's home scenario, with the same seeds and the same metrics, plus a held-out test set that
no approach was tuned on. It also evaluates two improvements that apply across approaches:

- **Improvement 1**, the harness itself.
- **Improvement 2**, removing the cart position from the black-box inputs (§11.5).
- **Improvement 3**, a model-free warm start (§11.7).

It also compares the two black-box approaches, A and C, in detail (§11.6).

The five approaches run unchanged, with their own defaults:

| | Approach | Code |
|:---|:---|:---|
| A | Black-box Lb-LSTM | `src/observers/blackbox_lstm.py` |
| B | Physics-informed PI-LSTM | `src/observers/pilstm_*.py` |
| C | Concurrent-learning Lb-LSTM | `src/observers/cl_lstm_observer.py` |
| D | Physics-structured integral CL (PI-ICL) | `src/observers/pi_icl_observer.py`, `el_linear_model.py` |
| E | Hybrid of B and D | `src/observers/hybrid_observer.py` |

**Headline result.** Approach E, built after the first round of this benchmark, has the lowest
steady-state θ̇ error in every scenario and the best held-out prediction in every scenario
(§11.2, §11.4). It was built from two findings of that first round: B was the most reliable
estimator, and D had the best model when the data were rich. §10 explains what it changes.

### 11.1 Protocol

The common observer structure is Diagram 3 (§5).

![Benchmark harness](figures/diagrams/benchmark_harness.svg)

**Diagram 14.** How every approach is evaluated. The seven models run online on the three training
scenarios, which gives the velocity metrics. Each is then frozen, decoupled from its observer and
driven by held-out inputs, which gives the prediction metrics. The gated warm start (§11.7) is an
optional wrapper around the online run.

**Training scenarios.** Each is the validation scenario of one approach, reproduced exactly
(`src/benchmark/scenarios.py`):

| | Home of | Setting | Noise |
|:---|:---|:---|:---|
| S1 | A | Hanging pendulum, <i>u</i> = 2 sin 1.5<i>t</i> + 1.2 cos 3<i>t</i>, θ<sub>0</sub> = π − 0.4, 50 s | U(±0.5°) |
| S2 | B | Swing-through from 0.5 rad off upright, <i>u</i> = 2 sin 3<i>t</i> + 1.2 cos 6<i>t</i>, pendulum mass and inertia +50 % at 25 s, 50 s | U(±1°) |
| S3 | C | Weak excitation (non-PE) <i>u</i> = 3<i>e</i><sup>−<i>t</i>/8</sup> sin 1.6<i>t</i>, hanging, 60 s | U(±0.5°) |

Exact definitions:

| | S1 | S2 | S3 |
|:---|:---|:---|:---|
| Input <i>u</i>(<i>t</i>) | force on the cart in **newtons**: 2 sin 1.5<i>t</i> + 1.2 cos 3<i>t</i> | 2 sin 3<i>t</i> + 1.2 cos 6<i>t</i> N | 3<i>e</i><sup>−<i>t</i>/8</sup> sin 1.6<i>t</i> N |
| Initial state (<i>x</i>, <i>ẋ</i>, θ, θ̇) | 0 m, −0.507 m/s, π − 0.4 rad, 0 | 0 m, −0.2535 m/s, 0.5 rad (θ = 0 is upright), 0 | 0.109 m, −0.708 m/s, π − 0.3 rad, 0 |
| Duration; steady window | 50 s; 35–50 s | 50 s; 35–50 s | 60 s; 45–60 s |
| Angle noise | U(±0.5°) | U(±1°) | U(±0.5°) |
| Plant change | none | <i>m</i> and <i>I</i> × 1.5 at 25 s | none |
| Range reached | <i>x</i> within ±0.45 m; θ 2.74–3.63 rad | θ 0.5–5.6 rad (through upright); <i>x</i> within ±0.16 m | <i>x</i> within ±0.35 m; θ 2.69–3.60 rad |

Common to all three:

- **Plant and step:** the plant of §2.3 (<i>M</i> + <i>m</i> = 2.63 kg), 1 ms steps, noise seed 42 + seed.
- **Actuator:** the input is applied directly as force. The actuator model (dead-zone, stiction,
  volts to newtons) is off.
- **Cart sensor:** U(±0.2 mm) noise.
- **Quantization:** both encoders are quantized after the noise, to 4096 counts per metre (0.24 mm)
  and 4096 counts per revolution (1.53 mrad).
- **Starting cart velocity:** it cancels the input's average drift, so the cart stays on the track:
  −2/(1.5 · 2.63) for S1, −2/(3 · 2.63) for S2. For S3 it comes from the drift-cancelling helper,
  which gives a zero-mean velocity and a centred excursion.

**Held-out test inputs.** These four inputs were defined for this benchmark before any result
existed, and no approach was tuned on them:

- H1: a filtered square wave.
- H2: a random-phase multisine on frequencies absent from every training input.
- H3: a slow chirp from 0.1 to 0.6 Hz.
- H4: a pulse train.

Each runs for 12 s from the hanging equilibrium, starting at the drift-cancelling cart state
(the cart never reaches a bumper), on the plant each model ended its training on. For S2 that
is the post-step plant.

**Normalization.** A and C receive the data-driven input normalization that B's validation gave
A: offsets and scales from the first 5 s of encoder data. B, D and E need none.

**Metrics.** 5 seeds per scenario; each seed changes the noise realization and the
initialization.

- **Velocity reconstruction:**
  - RMSE of <i>ẋ</i> and θ̇ over the transient (0.1–5 s) and the steady window (last 15 s).
  - Peak θ̇ error over 0.1–2 s.
  - Post-step RMSE (S2 only).
- **Held-out prediction.** Each model is frozen at the end of training and decoupled from its
  observer (`src/benchmark/models.py`, one twin interface for all of them).
  - One-step NMSE of <i>ẍ</i> and θ̈ on the true states.
  - 0.5 s short-horizon NMSE of <i>x</i> and θ, restarting from the true state every 0.5 s.
  - Long free runs are not scored: the plant is marginally stable near the hanging
    equilibrium, so they diverge for every model (§8.9.2).

### 11.2 Velocity reconstruction (cold start)

Median over 5 seeds of the steady-window RMSE (last 15 s). No run diverged.

| | S1 θ̇ [rad/s] | S2 θ̇ | S3 θ̇ | S1 ẋ [m/s] | S2 ẋ | S3 ẋ | S2 post-step θ̇ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.0149 | 0.0359 | 0.0100 | 0.0021 | 0.0057 | 0.0019 | 0.0462 |
| B | 0.0094 | 0.0202 | 0.0094 | 0.0018 | 0.0025 | 0.0018 | 0.0218 |
| C | 0.0135 | 0.0662 | 0.0094 | 0.0018 | 0.0043 | **0.0017** | 0.0787 |
| D | 0.0295 | 0.0187 | 0.0148 | 0.0019 | 0.0018 | 0.0018 | 0.0179 |
| **E** | **0.0088** | **0.0175** | **0.0088** | **0.0018** | **0.0017** | 0.0017 | **0.0176** |

Bold marks the best in each column, judged on the unrounded values. On ẋ in S3 every model is at
the encoder limit: C (0.001745) and E (0.001747) are tied. The x-free variants A-x and C-x are
compared with A and C in §11.6.

![Velocity](figures/shared_benchmark/velocity.png)

**Figure 23.** All seven models on the three scenarios. Left: steady-state pendulum-velocity error.
Middle: steady-state cart-velocity error. Right: peak pendulum-velocity error during start-up
(0.1–2 s). Bars are medians over 5 seeds; whiskers span min to max; log scale.

> **What it shows.** In the left panel, E (purple) has the shortest bar in all three scenarios.
> D (yellow) is tall on S1, and C and C-x (greens) are the tallest on S2. In the middle panel,
> the black boxes A, A-x and C are clearly worse on S2, while B, D and E are near the encoder
> limit everywhere. In the right panel, all models have about the same start-up peak on S1 and
> S3; on S2, E's peak is the lowest and D's the highest.
>
> **What it means.** The hybrid E is the most accurate velocity observer in steady state
> wherever it runs. The start-up peak is almost the same for every approach, because at the start
> nobody's model knows gravity yet; only on the large swing does E's faster learning help.

- **E has the lowest θ̇ error in every scenario.** Its margin over the previous best is 6 % on S1
  and S3 (over B) and 7 % on S2 (over D). The seed ranges of E and the runner-up overlap
  each time, so the gain in steady state is consistent but small.
- **Among A–D, B is the most reliable.** It is best or tied on the two hanging scenarios and a
  close second on S2.
- **D is strong on S2 but worst on θ̇ in S1.** S2 is its design scenario, where the whole
  configuration space is swept. On the hanging scenarios, with swings of ±0.4 rad, D's normalized
  pendulum regression has a degenerate solution and its inertia scale runs away (§10.2). The
  effect is visible on S1, where D's θ̇ RMSE is 3× B's.
- **C's history stack hurts on S2.** Its stored windows predate the mass step and C has no change
  detector, so it clings to the old plant (post-step θ̇ RMSE 0.079 vs A's 0.046).

**Position tracking.** The observer's own position error is x̃<sub>1</sub> = <i>y</i> − <i>x̂</i><sub>1</sub>, the measurement
minus the estimate. It is shown here with the error of the estimate against the true position.
Pendulum angle, steady window, median over 5 seeds [mrad]:

| | <i>y</i> − <i>x̂</i><sub>1</sub>, S1 | S2 | S3 | true − <i>x̂</i><sub>1</sub>, S1 | S2 | S3 |
|:---|---:|---:|---:|---:|---:|---:|
| A | 6.13 | 11.73 | 5.11 | 3.49 | 5.93 | 0.76 |
| B | 5.17 | 10.30 | 5.11 | 1.01 | 1.93 | 0.67 |
| C | 5.76 | 17.86 | 5.27 | 2.78 | 14.61 | 1.55 |
| D | 7.56 | 10.36 | 7.04 | 5.64 | 2.22 | 4.98 |
| E | **5.11** | 10.40 | 5.13 | **0.81** | 2.37 | **0.65** |
| Sensor noise alone, <i>y</i> − true | 5.06 | 10.10 | 5.07 | | | |

- **The tracking error y − x̂<sub>1</sub> is almost entirely the sensor's own noise.** B and E sit
  within 3 % of it.
- **Against the true angle, E's estimate is off by only 0.65–2.4 mrad,** four to eight times less
  than the measurement: the observers filter the noise out of the position as well.
- **The worst trackers are D on S1 and S3 and C on S2,** matching their velocity errors.
- **The cart behaves the same way.** The observers' estimates are 0.06–1.0 mm from the true
  position, against 0.135 mm of sensor noise.

These figures come from `python experiments/run_sim_position_tracking.py`, with the benchmark's
settings, 5 seeds, cold start. Its velocity RMSE matches the table above to the digit.

### 11.3 Transient behaviour and recovery from the plant change

Median over 5 seeds. Post-step RMSE is over 25–30 s of S2, right after the +50 % mass and inertia
step.

| | θ̇ RMSE 0.1–5 s, S1 | S2 | S3 | Peak θ̇ error 0.1–2 s, S1 | S2 | S3 | Post-step θ̇ RMSE, S2 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.059 | 0.166 | 0.052 | 0.176 | 0.439 | 0.129 | 0.0462 |
| A-x | 0.058 | 0.174 | 0.052 | 0.176 | 0.469 | 0.129 | 0.0516 |
| B | **0.053** | 0.148 | **0.043** | **0.170** | 0.459 | **0.124** | 0.0218 |
| C | 0.058 | 0.157 | 0.044 | 0.176 | 0.456 | 0.129 | 0.0787 |
| C-x | 0.057 | 0.160 | 0.044 | 0.176 | 0.483 | 0.129 | 0.0890 |
| D | 0.073 | 0.174 | 0.068 | 0.180 | 0.533 | 0.130 | 0.0179 |
| E | 0.070 | **0.105** | 0.058 | 0.175 | **0.381** | 0.128 | **0.0176** |

- **Every learned observer has a start-up transient.** The peak error is 0.12–0.53 rad/s, against
  steady RMSE of 0.009–0.07 rad/s.
  - E shortens it where the motion is large: on S2 its transient RMSE is 0.105 (B 0.148, D 0.174)
    and its peak 0.381 (B 0.459, D 0.533).
  - On the small-swing scenarios S1 and S3, B still has the lowest transient error.
  - It is not high-gain peaking: no gain is scaled up.
  - It is a *model-learning* transient, lasting until Φ̂ has adapted.
  - Weight projection bounds the weights, not this transient.
  - The warm start of §11.7 removes the cart part of it, but not the pendulum part.
- **Recovery after the step ranks by structure.**
  - D and E are best: they detect the change and re-identify.
  - B is next.
  - C is worst, because its stack still holds pre-step windows.

  In D's own run of S2 (§9.1), the peak θ̇ error in 25–27 s is 0.110 (A), 0.054 (B) and
  0.045 rad/s (D).
- **D pays for identification with the largest initial transient** (0.533 rad/s on S2). It starts
  from a weak prior with a small instantaneous gain, and concurrent learning switches on only once
  the rank gate opens, about 3 s in.

### 11.4 Held-out prediction

Median over the 4 held-out inputs × 5 seeds.

| | One-step θ̈ NMSE S1 | S2 | S3 | 0.5 s θ NMSE S1 | S2 | S3 |
|:---|---:|---:|---:|---:|---:|---:|
| A | 2.33 | 80.7 | 1.84 | 0.161 | 6.49 | 0.170 |
| B | 0.046 | 0.061 | 0.179 | 0.0055 | 0.0058 | 0.012 |
| C | 2.41 | 108.7 | 1.80 | 0.159 | 9.44 | 0.096 |
| D | 0.268 | 0.0039 | 0.301 | 0.026 | 0.0002 | 0.031 |
| A-x | 1.67 | 20.4 | 0.917 | 0.129 | 1.11 | 0.057 |
| C-x | 0.884 | 14.4 | 0.326 | 0.085 | 0.887 | 0.029 |
| **E** | **0.0016** | **0.0020** | **0.0032** | **0.00014** | **0.00015** | **0.00025** |

Bold marks the best of all seven models. Among A–D alone, B is best after S1 and S3 and D after S2.

![Held-out](figures/shared_benchmark/held_out.png)

**Figure 24.** All seven models, frozen after training on each scenario, predicting the four held-out
inputs. Left: one-step pendulum-acceleration error. Middle: one-step cart-acceleration error.
Right: 0.5 s pendulum-angle prediction error. Bars are medians; whiskers span min to max; log
scale over nine decades.

> **What it shows.** The bars split into two groups. The black boxes (A, C, A-x, C-x) sit mostly
> between 0.1 and 100, often around or above 1, i.e. no better than predicting the average. The
> physics-structured models sit far lower. B is near 0.005–0.2, D drops to about 0.004 after the
> swing-through S2 but not after S1 and S3, and E is near 0.001 on pendulum acceleration and
> 0.00001 on cart acceleration in every scenario.
>
> **What it means.** Building physics into the model is what lets it predict situations it has
> not seen. E's model is effectively the true rig, whichever training data it learned from.

- **E is the best model in every scenario, by a wide margin after hanging-only data.** After S1
  and S3 its one-step θ̈ NMSE is 29× and 56× lower than B's, and 170× and 93× lower than D's.
  After S2 it is 2× lower than D's. Its 0.5 s θ NMSE is about 0.0002 whatever the training
  scenario: the model it identifies from small swings is as good as the one from the swing-through.
  - These inputs were fixed before E existed and E was not tuned on them, so this is the
    independent test of the hybrid.
  - The spread over seeds and tests is wide (θ̈ NMSE from 0.00004 to 0.13), as for every model.
- **Structure generalizes; black boxes do not.**
  - The physics-structured models (B, D, E) are 1–4 orders of magnitude better than A and C on
    inputs they never saw.
  - After S2, A's and C's θ̈ NMSE runs to 80–110, worse than predicting the mean. They learned
    whatever the swing-through visited, including the cart position (§11.5), and extrapolate badly
    near the hanging equilibrium.
- **D needs rich data; E does not.** After S2, D's θ̈ NMSE is 0.004 and its 0.5 s θ NMSE 0.0002:
  effectively the true rigid-body model. After hanging-only data (S1, S3), B's model generalizes
  better than D's. E removes that dependence (§10.2).
- **Among the black boxes, C-x generalizes best.** It combines concurrent learning with
  improvement 2 and beats both A variants on every scenario (§11.6).

### 11.5 Improvement 2: remove the cart position from the black-box inputs

The dynamics do not depend on the cart position <i>x</i>: it is a cyclic coordinate. B, D and E build
this in (§7.2.5). A and C see <i>x</i> as an input, so a test that visits cart positions the training
did not forces them to extrapolate in a direction the true dynamics ignore. The fix is to set
<i>x</i>'s input scale to 0 (the A-x and C-x variants).

**Why it matters.** The rig's Lagrangian does not depend on <i>x</i>: $\partial\mathcal L/\partial x = 0$.
So <i>M</i>, <i>C</i>, <i>G</i>, and the acceleration field <i>g</i> are invariant under translations of the cart, but
nothing makes an unconstrained network invariant too. Setting <i>s</i><sub><i>x</i></sub> = 0 imposes the translation
symmetry exactly. The observer still uses <i>x̂</i> in its error signals; only the *model input*
loses it.

**Ratio of original to x-free median NMSE** (above 1 means the x-free model is better):

| | S1 | S2 | S3 |
|:---|---:|---:|---:|
| A / A-x, one-step θ̈ NMSE | 1.40× | 3.96× | 2.01× |
| C / C-x, one-step θ̈ NMSE | 2.73× | 7.53× | 5.51× |
| A / A-x, 0.5 s θ NMSE | 1.25× | 5.86× | 3.01× |
| C / C-x, 0.5 s θ NMSE | 1.87× | 10.65× | 3.28× |

Per-seed differences:

| Change (x-free minus original), median over seeds | S1 | S2 | S3 |
|:---|:---:|:---:|:---:|
| A-x vs A: one-step θ̈ NMSE | −1.79 (better in 3/5 seeds) | −131 (5/5) | −3.99 (4/5) |
| C-x vs C: one-step θ̈ NMSE | −1.65 (4/5) | −94.6 (5/5) | −3.11 (5/5) |
| A-x vs A: 0.5 s θ NMSE | −0.023 | −3.68 | −0.027 |
| C-x vs C: 0.5 s θ NMSE | −0.093 | −6.59 | −0.119 |
| A-x / C-x vs original: steady θ̇ RMSE | −0.0005 / +0.0003 | −0.0023 / −0.0022 | +0.0001 / +0.0001 |

- **Held-out prediction improves in 26 of 30 (model, scenario, seed) cases.** The median
  one-step θ̈ NMSE falls by 1.4–7.5×. The largest gain is after S2, where the swing-through's
  cart positions were furthest from the tests'.
- **Online velocity estimation is unchanged.** The observer's feedback compensates for the model
  either way; the input change matters when the model runs on its own.
- **One line, no downside observed.** The change is a single input scale, and it should be the
  default for any black-box model of a system with cyclic coordinates.

**Checked again with three seeds, on the rig, and for invariance (14 Nov 2026).** The variants are
A, C (cart position in the network input, the default) and A-x, C-x (x input scale 0). Everything
else is identical, including C's stack of 48 and its rank gate, and so is the parameter count (1440):
the x column stays in the network and receives a zero input. Run with
`python experiments/run_cart_position_ablation.py` and `... --rig-eval`.

Pendulum-velocity RMSE in mrad/s, mean [min–max] over 3 seeds. Simulation is scored against the
truth over the steady window. The rig is scored against the reference over the second half, as the
median over the runs of each type and the full protocol of §12.5.4:

| | S1 | S2 | S3 | Rig free swing | Rig two-tone | Rig fading | Rig mass step |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A-x | 14.3 [14.2–14.4] | 33.8 [29–39] | 9.6 [8.4–10.3] | **44** [31–57] | 44.7 [39–52] | 12.0 [11.6–12.4] | 46.3 [41–52] |
| A | 14.6 [13.7–15.3] | 33.9 [32–36] | 9.6 [8.5–10.2] | **444** [35–670] | 40.2 [37–47] | 12.0 [11.7–12.3] | 41.8 [39–46] |
| C-x | 15.0 [13.3–16.5] | 66.1 [58–77] | 9.2 [8.9–9.4] | 11.9 [11.3–12.8] | 17.6 [16.4–19.7] | 11.0 [10.8–11.2] | 23.1 [19–30] |
| C | 14.4 [12.6–17.6] | 68.7 [66–74] | 9.2 [8.4–10.0] | 10.7 [10.0–11.2] | 17.1 [16.0–18.2] | 11.2 [10.8–11.7] | 19.0 [17.6–19.9] |

Held-out prediction of the four held-out rig runs, 0.5 s θ NMSE, by training run:

| | Trained on free swing | Two-tone | Fading |
|:---|---:|---:|---:|
| A-x | **26** [10–44] | 0.33 [0.29–0.41] | 0.99 |
| A | **105** [28–205] | 0.30 [0.25–0.32] | 1.03 |
| C-x | 14 [11–17] | 0.20 [0.19–0.22] | 0.61 [0.55–0.67] |
| C | 33 [16–46] | 0.30 [0.20–0.44] | 0.52 [0.44–0.59] |

- **Without x, A fails far less on the free swings.**
  - Trial 2: with x, A fails in every seed (0.76–1.08 rad/s); without x, it doesn't (0.035–0.057).
  - Trial 3: two of three seeds still fail without x, but less badly (0.19 and 0.43 rad/s, against
    0.63 and 0.67 with x).
  - The cause is the normalisation: on a free swing the cart moves less than 1 mm, so x is scaled by
    about 975 per metre, and a few encoder counts become a large input.
- **Elsewhere x makes no measurable difference to velocity.**
  - In simulation, every difference is within the seed spread.
  - On the rig's driven and fading runs, the differences are at most 4.5 mrad/s, within the seed
    spread or below the reference's error of about 2 mrad/s (§12.4).
  - Gain, lag and noise are the same with or without x. The exception is A on the free swing.
- **For prediction, x hurts after training on a free swing** (A: 105 against 26; C: 33 against 14).
  After training on the other runs, the differences go both ways and the seed ranges overlap.
- **The networks learn a false dependence on x.** Shifting only the network's x input by ±0.1 m
  changes the θ̇ estimate by:
  - 1–37 mrad/s (A) and 4.5–90 mrad/s (C) in simulation, where the true dynamics contain no x at all;
  - 2–17 and 3–14 mrad/s on the rig's two-tone and fading runs.

  Replacing x with a time-shuffled copy changes it by similar amounts. The changes make the estimate
  neither consistently worse nor better: C on S2 even improves when x is shuffled (68.7 → 54.1),
  which is the signature of an arbitrary learned dependence. On the free swing a 0.1 m shift is
  97 normalised units and saturates the network (C: 10.7 → 490 mrad/s).
- **No real position-dependent force shows up on the rig.**
  - Refitting the cart model of §12.5.3 with a term k<sub>1</sub>x gives k<sub>1</sub> = −0.27 m/s² per m, a weak
    pull towards the centre (about 0.7 N/m).
  - It raises the in-sample R² by 0.003, and its cross-validation is mixed: +0.013 from the two-tone
    runs to the fading runs, −0.003 the other way.
  - At the largest excursion (0.29 m) it would be 0.08 m/s², a quarter of the Coulomb friction, and
    it may be an artefact of the centring loop, whose command contains −1.5x.
  - A tilted track is a constant force, not a position-dependent one, and is already modelled.
- **Conclusion.** Removing x costs nothing measurable and removes most of A's free-swing failures,
  so A-x and C-x are the safer black-box variants. The defaults, and the A and C numbers of §11 and §12.5.4, are
  unchanged: they include x.

### 11.6 Approach A vs Approach C

§8.9 compares A and C on C's own protocol, which C's defaults were chosen on (§8.10). This section
repeats the comparison on the shared benchmark, where neither approach was tuned:

- **Scenarios.** S1 (A's home: hanging, two-tone input), S2 (B's home: swing-through with a +50 %
  mass step) and S3 (C's home: weak, fading, non-PE input). See §11.1.
- **Seeds and normalization.** 5 seeds per scenario, the same data-driven input normalization
  for both, cold start.
- **Prediction tests.** The four held-out inputs H1–H4, fixed before any result existed.
- **Variants.** A-x and C-x are the same observers with the cart position removed from the
  network input (§11.5).

`python scripts/compare_a_c.py` reads the shared-benchmark CSVs for the tables and the bar chart
(Figure 25), and reruns A and C on seed 0 for the error-over-time plot (Figure 26).

**Medians over 5 seeds** (prediction: also over the 4 held-out inputs); lower is better; the
better of A and C is in bold, and the best of all four is marked †.

| Metric | Scenario | A | C | A-x | C-x |
|:---|:---|---:|---:|---:|---:|
| Steady θ̇ RMSE [rad/s] | S1 | 0.0149 | **0.0135** † | 0.0143 | 0.0162 |
| | S2 | **0.0359** † | 0.0662 | 0.0389 | 0.0691 |
| | S3 | 0.0100 | **0.0094** † | 0.0100 | 0.0094 |
| θ̇ RMSE, 0.1–5 s [rad/s] | S1 | 0.0594 | **0.0578** | 0.0584 | 0.0573 † |
| | S2 | 0.166 | **0.157** † | 0.174 | 0.160 |
| | S3 | 0.0516 | **0.0437** † | 0.0523 | 0.0442 |
| Held-out one-step θ̈ NMSE | S1 | **2.33** | 2.41 | 1.67 | 0.884 † |
| | S2 | **80.7** | 108.7 | 20.4 | 14.4 † |
| | S3 | 1.84 | **1.80** | 0.917 | 0.326 † |
| Held-out 0.5 s θ NMSE | S1 | 0.161 | **0.159** | 0.129 | 0.0854 † |
| | S2 | **6.49** | 9.44 | 1.11 | 0.887 † |
| | S3 | 0.170 | **0.0964** | 0.0566 | 0.0294 † |

On S3 the steady θ̇ RMSE of C and C-x is equal to the shown precision.

**Seeds where C beats A** (out of 5; for prediction, comparing each seed's median over the four
held-out inputs):

| Metric | S1 | S2 | S3 |
|:---|:---:|:---:|:---:|
| Steady θ̇ RMSE | 3 | **0** | **5** |
| Held-out one-step θ̈ NMSE | 4 | 2 | 3 |
| Held-out 0.5 s θ NMSE | 3 | 3 | 2 |

**Seed ranges of the steady θ̇ RMSE** [min, max]: S1: A [0.0137, 0.0156],
C [0.0126, 0.0188]. S2: A [0.0317, 0.0430], C [0.0458, 0.0850]. S3: A [0.0083, 0.0103],
C [0.0081, 0.0100].

![Approach A vs Approach C](figures/comparisons/a_vs_c.png)

**Figure 25.** Approach A against Approach C on the shared benchmark, with their x-free variants.
Panels from left: steady-state pendulum-velocity error, pendulum-velocity error during start-up
(0.1–5 s), held-out one-step acceleration error, held-out 0.5 s angle-prediction error. Bars are
medians; whiskers span min to max over seeds (and held-out inputs). All axes are logarithmic.

> **What it shows.** In the two velocity panels, A (blue) and C (light green) are close on S1
> and S3, with C slightly lower, but C is almost twice as high as A on S2 in steady state. In the
> two prediction panels, A and C are similar on S1 and S2, and C is lower on S3 for the 0.5 s
> prediction. The x-free variants (pink A-x, dark green C-x) are lower than their originals in
> every prediction bar, and C-x is the lowest of the four everywhere. The prediction whiskers
> span two to three orders of magnitude.
>
> **What it means.** C's memory helps where it was designed to: weak excitation and a plant that
> does not change. It hurts after a sudden plant change, because the memory still holds data from
> the old plant. Removing the cart position from the inputs helps both black boxes, and helps C
> most. Even so, the best black box (C-x) predicts held-out inputs 100–7000× worse than the
> physics-structured hybrid E (§11.4).

![Approach A vs Approach C, error over time](figures/comparisons/a_vs_c_velocity_error.png)

**Figure 26.** Seed 0. Pendulum-velocity error of A and C over time (0.5 s moving RMS, log
scale) on the three benchmark scenarios, rerun with the shared benchmark's harness and settings.
The dotted line marks the mass step on S2.

> **What it shows.** On S1, both errors settle to 0.01–0.03 rad/s. A has a burst to about 0.08
> around 12 s that C does not have; after that the two lines cross back and forth. On S2, both sit
> near 0.1 for the first 10 s. From about 15 s, and above all after the mass step at 25 s, C keeps
> bursting back to 0.1–0.15 while A mostly stays at 0.02–0.05. On S3, C falls faster during the
> first 15 s (A peaks near 0.06 at 5 s); after that both stay near 0.01.
>
> **What it means.** This is where the medians in the table come from. C's stored data help
> early, while the input is still informative (S1 and S3). On S2 the stack holds data from parts of
> the swing the pendulum keeps leaving, and after 25 s from the old, lighter pendulum, so concurrent
> learning repeatedly pulls the model the wrong way.

**Findings.**

1. **On C's home scenario S3 (weak, non-PE input), C is the better observer and the better
   predictor.** Its steady θ̇ error is lower in all 5 seeds, its start-up error is
   15 % lower (0.0437 vs 0.0516), and its 0.5 s angle prediction is 1.8× better (0.096 vs 0.170).
   One-step θ̈ is a tie (1.80 vs 1.84). This confirms the finding of §8.9 on held-out
   inputs that were not used to choose C's settings.
2. **On A's home scenario S1, the two are tied.** C's median steady error is 9 % lower, but its
   seed range is wider ([0.0126, 0.0188] against [0.0137, 0.0156]) and it wins only 3 of 5 seeds.
   Held-out prediction is the same within the spread.
3. **On S2 (swing-through with a +50 % mass step), C is clearly worse.** Its steady θ̇
   error is 1.8× A's, in every seed, and the seed ranges do not overlap. Its held-out prediction is
   also worse (one-step 108.7 against 80.7). The cause is the stack: it fills with pre-step data
   and C has no change detector, so concurrent learning keeps pulling the model back to the old
   plant (post-step θ̇ RMSE 0.079 against A's 0.046, §11.3; the bursts in Figure 26).
   D's detector (§9.5) could be added to C.
4. **C benefits most from removing the cart position.** C-x is the best black box on held-out
   prediction in every scenario: its one-step θ̈ NMSE is 2.6× (S1), 5.6× (S2) and
   5.6× (S3) lower than A's, and its 0.5 s θ NMSE 1.9×, 7.3× and 5.8× lower. The stack
   stores informative points, and without <i>x</i> those points are not tied to cart positions the
   tests never revisit. The x-free change leaves online velocity estimation unchanged.
5. **Neither replaces a structured model as a predictor.** C-x's held-out one-step
   θ̈ NMSE (0.33–14) is still two to four orders of magnitude above E's (0.002–0.003).

**Verdict.** Among the black boxes, C (preferably C-x) is the right choice when the excitation is
weak and the plant does not change. A is the safer choice when the plant can change abruptly.
For a model that has to predict, the physics-structured approaches (B, D, E) are far ahead of
both.

### 11.7 Improvement 3: model-free warm start

Every observer starts from <i>q̂</i> = <i>y</i>(0) and $\hat{\dot q} = 0$. In all three scenarios the
cart starts moving, at the drift-cancelling velocity, while the pendulum starts at rest.
`src/benchmark/warm_start.py` wraps any observer:

1. **Run the observer normally from the first sample**, and buffer the first 0.1 s of encoder data.
2. **Fit.** Fit a quadratic and differentiate it at the last sample (a causal Savitzky–Golay
   end-point estimate).
3. **Gate.** For each coordinate, test whether the fitted velocity is significant:
   $|\dot q_{fit}| \gt 3\sigma_v$, with σ<sub><i>v</i></sub> taken from the fit residual.
4. **Inject.** For significant coordinates only, overwrite the position and velocity estimates
   with the fit, and re-initialize that coordinate's auxiliary filter exactly as at start-up
   (<i>p</i> = (α + <i>k</i><sub><i>r</i></sub>)<i>q̃</i>, ν = 0).

Nothing else is touched: not the other coordinate, not the LSTM memories, not the weights. The
wrapper amounts to a new initial condition for part of the observer state, so every stability
argument still applies.

**Why position, velocity and filter are reset together.**

- **Velocity only:** injecting only the velocity leaves the position estimate and the filter
  states inconsistent with it, and the cart error re-grows to about 0.2 m/s.
- **Whole observer:** resetting the whole observer at 0.1 s discards the adaptation done so far and
  restarts the filter transient. The pendulum channel then gets worse (θ̇ RMSE up to +16 %, peak up
  to +27 %).
- **This design:** resetting one coordinate's position, velocity and filter keeps the cart error
  below 0.02 m/s after injection.

**Result.** Warm / cold ratio of the median over 5 seeds (below 1 = warm start is
better):

| | ẋ RMSE 0.1–5 s | Peak ẋ error 0.1–2 s | θ̇ RMSE 0.1–5 s | Peak θ̇ error 0.1–2 s | Steady θ̇ RMSE |
|:---|:---:|:---:|:---:|:---:|:---:|
| S1 (all 7 models) | 0.06–0.37 | 0.04–0.21 | 1.03–1.08 | 1.12–1.14 | 0.90–1.07 |
| S2 | 0.56–0.83 | 0.27–0.65 | 1.00–1.02 | 0.98–1.00 | 0.95–1.00 |
| S3 | 0.07–0.18 | 0.05–0.11 | 1.00–1.05 | 1.00 | 0.99–1.01 |

![Warm start](figures/shared_benchmark/warm_start.png)

**Figure 27.** Start-up error (RMSE over 0.1–5 s) with cold start (light, left bar of each pair) and
warm start (solid, right bar), per model and scenario. Top: cart velocity. Bottom: pendulum
velocity.

> **What it shows.** In the top row, every solid bar is shorter than its light partner, often
> several times shorter: B, D and E drop the most, to about a quarter or less of their
> cold-start error on S1 and S3. In the bottom row, the pairs are almost equal on S2 and S3, and on S1 the
> warm-start bar is slightly taller for every model.
>
> **What it means.** Starting the cart's velocity estimate at a sensible value removes most of
> the cart's start-up error at no cost. It cannot fix the pendulum's start-up error, which comes
> from the model not yet knowing gravity, and on S1 it even makes the pendulum learn slightly
> more slowly.

- **Cart channel: large, consistent gains.** The transient error falls 1.2–15× and the peak
  1.5–27×. B, D and E gain most, because once their state is right their models hold it.
- **Pendulum channel: neutral on S2 and S3, slightly worse on S1.** On S1 it is 3–8 % worse
  (peak 12–14 %). The pendulum is not reset there, so the loss is indirect. The likely cause is
  that the large initial cart error acts as early excitation for the adaptation laws, and removing
  it slows the first second of model learning. This is a real trade-off.
- **What the warm start cannot fix.** The pendulum's early transient (peaks 0.12–0.53 rad/s)
  comes from the *unlearned model*. Only faster model learning reduces it, and no approach here
  does that within the first 2 s.
- **Steady state is unaffected.** The largest difference is 10 %, in C-x on S1; everything else
  is within ±8 %.

### 11.8 E with its rig settings

On the real rig, E runs with seven options that are off in simulation (§12.5.4). Here E runs on
S1–S3 with them switched on, in the same harness, with the same 5 seeds, cold start. The variants are:

- the two learning options alone and together: the coupling from the pendulum's own equation, and the
  learned gravity scale (§10.8);
- both options, with the learned scale started at 2.5 s<sup>−2</sup> instead of 5, more than 2× below the
  simulated pendulum's 6.3;
- the full rig preset of `experiments/run_rig_evaluation.py`. It adds the constant cart force, the
  force along the command, inertia leakage σ = 1 s<sup>−1</sup> and the inertia margin 0.02, and it switches
  change detection off.

The plain-E rows reproduce §11.2 and §11.4 exactly. Command: `python experiments/run_e_rig_options_sim.py`.

**Steady-window θ̇ RMSE** [rad/s] and **start-up θ̇ RMSE** (0.1–5 s), median over 5 seeds:

| | Steady S1 | S2 | S3 | Start-up S1 | S2 | S3 | S2 post-step |
|:---|---:|---:|---:|---:|---:|---:|---:|
| E (simulation settings) | 0.0088 | 0.0175 | 0.0088 | 0.070 | 0.105 | 0.058 | 0.0176 |
| + coupling from the pendulum | 0.0088 | 0.0177 | 0.0088 | 0.070 | 0.105 | 0.058 | 0.0173 |
| + learned gravity scale | 0.0086 | 0.0174 | 0.0088 | 0.070 | 0.105 | 0.058 | 0.0176 |
| + both | 0.0087 | 0.0176 | 0.0088 | 0.070 | 0.105 | 0.058 | 0.0175 |
| + both, scale started at 2.5 | 0.0086 | 0.0176 | 0.0088 | 0.073 | 0.161 | 0.061 | 0.0171 |
| Full rig preset | 0.0087 | 0.0177 | 0.0088 | 0.070 | 0.105 | 0.058 | 0.0163 |

**Held-out prediction**, median over the 4 held-out inputs × 5 seeds:

| | One-step θ̈ NMSE S1 | S2 | S3 | 0.5 s θ NMSE S1 | S2 | S3 |
|:---|---:|---:|---:|---:|---:|---:|
| E (simulation settings) | 0.0016 | 0.0020 | 0.0032 | 0.00014 | 0.00015 | 0.00025 |
| + coupling from the pendulum | 0.0049 | 0.0053 | 0.0025 | 0.00029 | 0.00041 | 0.00026 |
| + learned gravity scale | 0.0027 | 0.0009 | 0.0065 | 0.00025 | 0.00007 | 0.00076 |
| + both | 0.0048 | 0.0022 | 0.0101 | 0.00038 | 0.00020 | 0.00074 |
| + both, scale started at 2.5 | 0.0072 | 0.0022 | 0.0056 | 0.00062 | 0.00020 | 0.00032 |
| Full rig preset | 0.0041 | 0.0184 | 0.0100 | 0.00031 | 0.0019 | 0.00074 |

- **Velocity estimation does not change.** Every variant is within 2 % of E's steady θ̇ error in
  every scenario.
- **The learned gravity scale finds the simulated pendulum's value.** It re-sets after 5.4–8.3 s, to
  6.0–6.7 s<sup>−2</sup> (true 6.3), and to 5.8–6.7 s<sup>−2</sup> when started at 2.5. The bad start costs start-up accuracy on
  S2 (0.161 against 0.105), because the first re-set restarts the parameters.
- **Held-out prediction is 2–3× worse with the rig options**, and 9× worse after S2 with the full
  preset. The simulated cart has no friction or drive to hide the pendulum's reaction, so the cart's
  own equation already identifies the coupling well. Taking it from the pendulum's noisier equation
  only adds error there. After S2 the full preset's cart-acceleration NMSE rises from 0.00001 to
  0.034. The most likely cause is that change detection is off, so the stacks keep their pre-step
  windows; this has not been isolated.
- **The rig preset still beats A–D in most places.** After S1 and S3 its one-step θ̈ NMSE
  (0.0041, 0.010) is 11–18× below B's, the best of A–D there. After S2 it loses to D (0.018 against
  0.0039) but stays ahead of B (0.061).

**Why E has two presets.** The rig options fix things the rig has and the simulated plant does
not: an unknown pendulum frequency, a cart whose friction and drive hide the coupling, and
false alarms from the change detector. In simulation they cost some prediction accuracy and gain
nothing, so §11.2–§11.4 report E with its simulation settings and §12.5.4 with its rig settings.

### 11.9 Caveats

- **Simulation only.** The actuator dead-zone and stiction are off, as in every approach's own
  validation. The held-out inputs are near the hanging equilibrium. The simulated pendulum and
  drive are the manual's values, which differ from the recorded rig's (§2.3, §12.5). §12.5.4
  replays the models on that rig.
- **Each approach runs its own defaults.** A–D were each tuned on one of S1–S3, so each has
  a home advantage there. E was tuned on seed 0 of all three, after this benchmark's first round,
  so its S1–S3 velocity numbers are a validation result. The held-out inputs are the unbiased part
  of the comparison for every approach, E included.
- **C has no change detector.** Its S2 numbers reflect that. D's detector could be added to C.
- **Seed spread is wide for the black boxes.** The figure whiskers span up to two orders of
  magnitude on S2. Report medians together with their ranges.

---

## 12. Evaluating on recorded rig data

Everything before this section is simulation. `experiments/run_rig_evaluation.py` replays recordings from the
real rig through the same models. The observers use only the encoder readings and the commanded
input, and they are causal, so a replayed recording gives the estimates they would have produced
live. No balancing controller is needed: the pendulum hangs, and a weak cart-centring loop keeps the
cart on the track (§12.2).

The identification session of 6 Nov 2026 gave 16 runs, all in `data/rig/`. Its full record,
including the problems met in the lab, is Appendix A of [RIG_GUIDE.md](RIG_GUIDE.md); the results are
in §12.5. Four later sessions (26 Nov – 2 Dec 2026) ran the frozen E observer live inside the rig's
loops, up to upright balancing: §12.6, with the step-by-step account in RIG_GUIDE.md. The rig
in the lab is the Feedback digital pendulum **33-200 (mechanical unit) with the 33-201 controller**.
These are most likely the units the 33-936S manual itself describes: it calls them the "Digital
Pendulum mechanical unit" and the "Digital Pendulum Controller". The manual's parameter table, which
the simulations of §2 use, does not fit this pendulum (§12.5.2).

### 12.1 Recording folder

```
data/rig/
├── metadata.txt
├── run1_rest_trial1.csv
├── run2_freeswing_trial1.csv ... trial3.csv
├── run3_deadzone_trial1.csv
├── run4_twotone_trial1.csv ... trial3.csv
├── run5_fading_trial1.csv ... trial3.csv
├── run6_heldout_square.csv, run6_heldout_multisine.csv, run6_heldout_chirp.csv, run6_heldout_pulse.csv
└── run7_mass_step_twotone.csv
```

The run type is read from a keyword in the file name; the run number and trial suffix are free.
The amplitudes are those of the 6 Nov 2026 session.

| Keyword | Run | Used for |
|:---|:---|:---|
| `rest` | Zero input, pendulum hanging still, 20 s | Noise, encoder resolution, noise floor of the velocity reference (zero on the 6 Nov rig, whose hanging angle never changed by one count; see §12.4 for the reference's actual error) |
| `freeswing` | Zero input; pendulum lifted 15–30° by hand and released, 60 s | Identification run; pendulum frequency and damping |
| `deadzone` | Staircase of short ±pulses, 0.10 to 0.80 V, 45 s | Break-away voltage of the cart in each direction |
| `twotone` | <i>A</i>(2 sin 1.5<i>t</i> + 1.2 cos 3<i>t</i>) V, 50 s (shape of S1); <i>A</i> = 0.25 V in trial 1, 0.35 V in trials 2–3 | Identification run |
| `fading` | 0.40 · 3<i>e</i><sup>−<i>t</i>/8</sup> sin 1.6<i>t</i> V, 60 s (shape of S3) | Identification run |
| `heldout` | H1–H4 of §11.1 (square, multisine, slow chirp, pulse train), peak 0.7 V, 12 s each | Test runs: predicted, never learned from |
| `mass_step` | The 0.35 V two-tone run with a small stapler taped at the pendulum's bottom weight | Identification run on a changed plant; compare with `twotone` trials 2–3 |

**CSV format.** One file per run, sampled at 1 kHz, with a header row and four columns:
`time_s, cart_pos, pend_angle, command_v`. The CSVs are raw data: they are never edited; every
conversion is declared in `metadata.txt`. On this rig the vendor encoder block already outputs metres
and radians: the cart moves 0.078 m per 1024 counts and the pendulum encoder has 2048 counts per
revolution. `command_v` is the total command into the DAC, excitation plus centring loop.

**`metadata.txt`.** One `key = value` line per field. It declares the units (counts, metres,
radians, degrees, volts or newtons), the encoder resolutions, the amplifier gain, which angle reads
zero (hanging or upright), and the two sign conventions. `angle_sign = -1` mirrors the logged angle
about the hanging position, so a hanging pendulum stays at π whatever the logged convention. The
evaluation checks both signs against the physics and says which one to flip. For the 6 Nov 2026
session: `cart_units = m`, `angle_units = rad`, `angle_zero = upright` (the logged angle is π when
hanging), `angle_sign = -1` (§12.5), `command_units = V`. The optional
`pendulum_natural_frequency_rad_s` (here 5.478, measured on the free swings) sets the gravity scale of
models D and E (§12.5.4); left at 0, they keep the simulation's.

### 12.2 Recording protocol (as run on 6 Nov 2026)

`scripts/rig/rig_inputs.m` builds every run's input in MATLAB, and `scripts/rig/export_run.m`
writes each recording in the format of §12.1. Both are the exact code that ran; they avoid
implicit expansion and `table`/`writetable`, so they work on the lab PC's MATLAB R2009a.

**Lab set-up.** Windows XP, MATLAB 7.8 (R2009a) with Real-Time Windows Target and Simulink External
mode, an Advantech PCI-1711 card, and the vendor's "PendulumModels" 1.10 in
`C:\Feedback\Pendulum\Examples`.

**Simulink model (`obsrec.mdl`), built from the vendor's Cart Control real-time model**

1. In the set-point subsystem, set the Slider Gain to **0**, so the set point is always 0.
2. Delete the vendor "PID Controller with D part filter": its mask refuses a proportional gain
   below 10. In its place put a **Transfer Fcn** with numerator `[2.03 1.5]` and denominator
   `[0.02 1]` on the error <i>e</i> = 0 − <i>x</i>: this is the **cart-centring loop**,
   <i>K</i><sub><i>p</i></sub> = 1.5 V/m, <i>K</i><sub><i>d</i></sub> = 2.0 V·s/m, filter time constant 0.02 s. It stops drift; it does not
   balance anything.
3. Add (`++`) the loop output and a **From Workspace** block (Data = `u_run4` etc., sample time 0,
   interpolate on, output after the final value set to zero), and feed the sum to the Feedback DAC
   block.
4. A Mux into a **To Workspace** block `simout` ("Structure With Time", decimation 1): input 1 cart
   position, input 2 pendulum angle, input 3 the sum (the total DAC command).
5. Configuration Parameters (Ctrl + E): fixed-step solver `ode1`, step 0.001 s.
6. External Mode Control Panel → Signal & Triggering: source manual, mode one-shot,
   **Duration = run length × 1000 samples**, delay 0, "Arm when connecting to target" ticked.

**Check the loop's sign before recording.** A positive command must push the cart towards +x (the
end with the "Feedback" logo). With the numerator `[2.03 1.5]` the cart holds still at zero input;
with `[-2.03 -1.5]` the loop is positive feedback and the cart accelerates into an end stop.

**Every run**

1. Set the From Workspace Data, set Duration = <i>T</i> × 1000 and click Apply; set the stop time to
   <i>T</i> + 5 s.
2. Ctrl + D, Ctrl + S, Ctrl + B, and wait for "Successful completion of Real-Time Workshop build".
   From Workspace data are compiled into the real-time module, so **every change of input or
   amplitude needs a rebuild**.
3. Centre the cart by hand and let the pendulum hang completely still: the encoders start counting
   there (cart 0, angle π).
4. **Connect To Target → green Start on the controller → Run.**
5. When the input has ended, press the **red Stop** on the controller, **before** the model's stop
   time. The DAC may keep its last value after the model stops, and twice the cart ran into an end
   stop at that moment.
6. `export_run('run4_twotone_trial1', simout.time, simout.signals.values, [1 2 3])`.

**Order of runs (as recorded):** run1 rest; run3 staircase; run2 free swing ×3 (lifted to about
15°, 24° and 29°); run4 two-tone ×3 (0.25, 0.35, 0.35 V); run5 fading ×3; run6 held-out square,
multisine, chirp, pulse; run7 mass step (0.35 V, a small stapler taped at the pendulum's bottom weight before the run).

**Problems met, and their fixes**

- "Checksum mismatch. Target code needs to be rebuilt" on the first Connect: Ctrl + D, Ctrl + S,
  Ctrl + B, then Connect without touching the diagram.
- The amplitude rule "raise the two-tone to 0.40 V if the cart stays within ±0.25 m" was not
  followed literally: the real cart travels about 1.5× more than the simulation predicted (table
  below), so 0.35 V was used.
- The lab PC's clock reads October 2012, so file dates from it are meaningless, and the PC carries
  a USB "shortcut" virus that hides a pendrive's files. Copy the CSVs only, check that no `.lnk`,
  `.vbs`, `.exe`, `.inf`, `autorun` or hidden files come along, and reformat the pendrive afterwards.

**Predicted and measured cart travel.** Before the session the protocol was sized in simulation,
with the repo's actuator model (dead-zone +0.15 / −0.12 V, Coulomb friction 0.35 N, 2 N/V) and the
same loop. That simulation also showed why the loop is needed: started from rest, every sine input
ran the cart into an end stop. The real cart travelled more than predicted, because its actuator
differs from that model (§12.5):

| Input | Predicted, with the loop (m) | Measured (m) |
|:---|:---|:---|
| Run 3: pulse staircase to 0.8 V | −0.05 to +0.04 | −0.117 to +0.038 |
| Run 4: two-tone, <i>A</i> = 0.25 | −0.13 to 0.00 | −0.190 to +0.067 |
| Run 4: two-tone, <i>A</i> = 0.40 (predicted) / 0.35 (measured) | −0.23 to +0.10 | −0.251 to +0.133 |
| Run 5: fading, <i>A</i> = 0.40 | −0.12 to +0.24 | −0.174 to +0.294 |
| Run 6: square, 0.7 V | −0.13 to +0.16 | −0.251 to +0.244 |
| Run 6: chirp, 0.7 V | −0.07 to +0.14 | −0.151 to +0.217 |
| Run 6: multisine, 0.7 V | −0.05 to +0.05 | −0.153 to +0.090 |
| Run 6: pulse train, 0.7 V | −0.02 to +0.03 | −0.070 to +0.049 |

### 12.3 Running the evaluation

The commands are in [Real-rig data commands](#real-rig-data-commands). In short:
`--template` writes the metadata template, `--make-demo` writes simulated runs in the rig format
for a rehearsal, and `--data <folder>` evaluates a folder (models B, D and E by default; `--models
A B C D E` for every approach). The output files are listed there too.

### 12.4 What is reported, and what it can show

The rig has no velocity sensor, so there is no true velocity to score against.

1. **Run report.** Duration, cart travel, sample-time jitter, and whether the cart came near an end
   stop. Runs with an impact should be shortened or repeated: impacts are not modelled.
2. **Velocity estimate against a zero-phase reference.** The rig has no velocity sensor, so the
   reference is computed from the recorded positions (`reference_derivatives` in `src/rig/rig_data.py`):
   - **Method:** a Savitzky–Golay fit, cubic.
   - **Window:** 0.301 s, which is 301 samples at 1 kHz.
   - **Centred:** each estimate uses 0.15 s of past and 0.15 s of future samples, so it has no lag.

   This makes it far more accurate than any causal estimate, but it is itself an estimate, with an
   error of its own:

   | Run type | Pendulum speed, RMS [rad/s] | Error of the reference [rad/s] |
   |:---|---:|---:|
   | Free swing | 0.9–1.5 | 0.0015–0.0020 |
   | Two-tone, mass step | 0.3–0.4 | 0.0019–0.0022 |
   | Fading | 0.08 | 0.0037–0.0049 |
   | Held-out runs | 0.3–1.4 | 0.0024–0.0060 (pulse train) |

   The error has two parts:
   - **Smoothing.** It makes the reference read about 0.1 % low (0.9 % on the pulse train), with no
     lag and no offset. It grows with speed and with sharp motion.
   - **Encoder steps** (2π/2048 rad). They add a noise-like part of 0.0012–0.0041 rad/s. This part
     does not shrink when the pendulum barely moves, so it dominates on the fading runs.

   **Velocity differences between models smaller than these values are ties.** The held-out
   prediction (item 3) needs no velocity reference.

   How the figures were obtained (`python experiments/run_reference_accuracy.py`, about 10 s):
   - Each recording's angle, limited to frequencies below 20 rad/s, served as a known truth with an
     exact derivative.
   - That truth was re-quantized to encoder steps and passed through the reference.
   - The error was taken over the second half of each run.

   On a clean sine at the pendulum's frequency, without encoder steps, the smoothing error alone is
   1.7 × 10<sup>−4</sup> rad/s at 0.05 rad amplitude and 1.05 × 10<sup>−3</sup> rad/s at 0.3 rad.
   The evaluation also prints a noise floor from the rest run. On this rig that floor is zero: the
   hanging pendulum never changed by one encoder count, so the floor cannot show the encoder part.
3. **Held-out prediction.** Each model is frozen after each identification run and predicts the
   measured positions of the `heldout` runs 0.5 s ahead. This needs no velocity truth and is the
   most trustworthy comparison.
4. **Identified parameters.** <i>M</i> + <i>m</i>, <i>ml</i>, <i>I</i> + <i>m</i><i>l</i><sup>2</sup> and <i>mgl</i> from Approaches D and E, next to the
   datasheet values of §2.3. For the rig recorded on 6 Nov 2026, the datasheet's pendulum values
   are the wrong reference. Compare them with the measured frequency instead (§12.5.2): the
   pendulum's ω<sup>2</sup> = <i>mgl</i>/(<i>I</i> + <i>m</i><i>l</i><sup>2</sup>) and the coupling ω<sup>2</sup>/<i>g</i>.

On the simulated rehearsal recording (one trial per run, rest-run floor 0.008 rad/s), the pipeline
reproduces the benchmark ranking: θ̇ error against the reference 0.0139 (E), 0.0145 (B),
0.0364 (D), and E identifies <i>I</i> + <i>m</i><i>l</i><sup>2</sup> as 0.131 against 0.129. These numbers validate the pipeline
only; they are not rig results.

### 12.5 Results of the 6 Nov 2026 session

`python scripts/rig/characterise_rig.py` reproduces every number in §12.5.1–§12.5.3 in about 20 s.
§12.5.4 comes from `python experiments/run_rig_evaluation.py --data data/rig --models A B C D E`.

#### 12.5.1 Data integrity and the as-run inputs

- **All 16 recordings are complete.** Every file has the right header and row count, 1.000 ms steps
  with no gaps, starts at <i>t</i> = 0 with the cart at 0 and the angle at π, and reproduces the minima
  and maxima printed on the lab PC.
- **Both signals are pure encoder counts:** the cart moves in steps of 0.078/1024 m and the angle in
  steps of 2π/2048 rad, to within 7 × 10<sup>−6</sup> of a count.
- **The inputs are exactly those intended.** Subtracting the centring loop (its forward-Euler
  realisation, as Simulink ran it) from the logged total command recovers each run's nominal
  excitation to within 3 × 10<sup>−7</sup> V, the precision of the CSV, with no time lag. This
  confirms the column order, the loop's sign and gains, the timing, and the two-tone amplitudes
  (0.25 V for run4 trial 1; 0.35 V for trials 2–3 and run7). The held-out inputs have the shapes of
  the benchmark's H1–H4.

#### 12.5.2 The pendulum

- **Angle sign.** For any rigid pendulum hanging from the cart, a steady cart acceleration <i>a</i> tilts
  it by <i>a</i>/<i>g</i>, the bob lagging behind. Fitted on run4, run5 and run7, the logged angle responds
  with a gain of −0.104 rad per m/s² (all seven runs within ±0.0003; <i>R</i>² ≥ 0.98): it grows when the
  bob swings towards +x, the opposite of the repo's convention, so `angle_sign = -1`. The magnitude is
  2 % above 1/<i>g</i> = 0.102, independent of the fitting window. That suggests one of the vendor
  block's scale factors (metres per count or counts per revolution) is about 2 % off.
- **Natural frequency 5.478 rad/s** (period 1.147 s; equivalent pendulum length 0.327 m), from the
  three free swings after correcting each for its amplitude. The repo's simulated pendulum (§2.3) has
  about 2.51 rad/s: **this rig's pendulum is much shorter than the one the simulations assume.** The
  simulation's values come from the manual's parameter table (m = 0.23 kg, l = 0.36–0.4 m,
  I ≈ 0.099 kg·m²), which cannot describe this pendulum: a 0.23 kg pole of that length has an inertia
  about its centre of mass of only a few thousandths of kg·m², and the measured frequency requires the
  centre of mass to sit less than 0.327 m below the pivot. The 0.36–0.4 m is presumably the length
  of the pole, not the distance to its centre of mass. The rig also carries **two pendulum arms**,
  fixed to the same cart shaft so they turn together (the angle shows a single mode), and a short
  length of rod continues above the pivot, which shortens the effective length.
  - The manual does show the two arms (p. 3: "two pendulums are attached" to the shaft), but its
    table lists one "pole" of 0.23 kg without saying whether the values are per arm.
  - Doubling them would not fix the frequency: with two identical arms, mass and inertia double
    together, and the predicted frequency stays at 2.51 rad/s. Even a pendulum with no inertia of its
    own, all its mass 0.36 m from the pivot, would swing at only 5.22 rad/s.
  - What does not fit is the inertia value and the length taken as the distance to the centre of
    mass. Weighing an arm and finding its balance point settles it.
- **Damping is tiny:** ζ = 0.0009 at 15°, rising to 0.0017 at 30°. A swing of 30° still keeps 17°
  after 60 s.
- **The mass step.** For run7 a small stapler (not weighed) was taped at the pendulum's bottom
  weight. A mass added at the bob changes the swing frequency very little, because the frequency
  depends on where the mass sits, not on how much there is: here it rose by 0.15–0.19 %, 3–6 times the
  difference between run4 trials 2 and 3. The rise means the stapler sits slightly above the point
  0.327 m below the pivot. What a heavier pendulum does change is how hard it pushes on the cart. In
  the cart model of §12.5.3 fitted run by run, the coupling term is 0.0370 m in run7 against 0.0349
  and 0.0318 m in run4 trials 2–3, higher than both, as expected; but the difference is about the size
  of the spread between the two trials, so the step is suggested, not established. Its size relative
  to the pendulum's own mass is unknown until the stapler and the pendulum are weighed.

#### 12.5.3 The cart and its actuator

- **Break-away.** On staircase pulses that start with the cart at rest, the cart stays still at
  +0.10 V and starts at +0.15 V towards +x; towards −x it already moves at −0.10 V. The simulation's
  actuator model needs 0.325 V to start the cart.
- **A cart model fitted while the cart moves** (run4 and run5, <i>R</i>² = 0.86):
  <i>ẍ</i> = α<i>u</i> − β<i>ẋ</i> − <i>C</i><sub>±</sub> + δφ̈ + <i>c</i>, with

  | Term | Fitted | Simulation's model |
  |:---|---:|---:|
  | α, acceleration per volt | 3.51 m/s² per V | 0.76 (2 N/V on 2.63 kg) |
  | Coulomb friction, moving towards +x / −x | 0.122 / 0.088 V | 0.175 V, plus a dead-zone of +0.15 / −0.12 V |
  | Viscous friction | 0.25 V per m/s | about 0 |
  | Constant force <i>c</i> | −0.034 V (towards −x) | 0 |

  Only acceleration per volt is identifiable: the amplifier gain (N/V) and the cart mass cannot be
  separated without weighing the cart. The rig's manual (33-936S, p. 7) gives a command range of
  ±2.5 V for about ±20 N, i.e. about **8 N/V**, not the 2 N/V (20 N at 10 V) the simulations assume;
  with its cart and pendulum mass of 2.63 kg that predicts 3.0 m/s² per V, close to the 3.1–3.5
  measured. `metadata.txt` therefore uses 8 N/V. The steady push towards −x suggests a slightly tilted track,
  and it agrees with −x being the easier direction to start. The short staircase pulses alone give
  α ≈ 1.5, so the actuator has dynamics this model leaves out (motor back-EMF, belt compliance or a
  current-limited amplifier).
- **The vendor DAC block compensates friction itself.** According to the manual (p. 15–16, 46),
  the Feedback DAC block adds a static-friction compensation voltage (0.1 V each way by default) in
  the direction of the command, and clips the command at ±2.5 V. `command_v` is logged before that
  block, and its settings on this rig were not read. The break-away voltages above are therefore in
  logged volts, and part of the measured "friction" is the difference between the real friction
  and that compensation. The recordings show it: a term along sign(<i>u</i>) raises the fit's
  <i>R</i>² from 0.875 to 0.950, with a size of about 0.08 V, close to the default (§12.5.4).
- **The fitted model explains the extra travel.** Simulated in the rig's closed loop with each run's
  excitation, it reproduces the measured cart position to 5–12 mm RMS on every run, including the
  held-out runs and the staircase, which were not used in the fit. The real cart is 4–5 times
  stronger per volt, but the centring loop stiffens in proportion; the extra travel comes mainly from
  the simulation's 0.325 V stiction band, which swallowed much of each input.

![Rig characterisation](figures/rig/characterisation.png)

**Figure 28.** The rig characterised from the 6 Nov 2026 recordings. Top left: free swing released
at about 30°. Top right: the pendulum's natural frequency against swing amplitude. Bottom left:
measured cart position on the held-out square input, with the fitted cart model run in the same
closed loop. Bottom right: cart travel during each staircase pulse that starts from rest.

> **What it shows.** The free swing decays very slowly, from 30° to 17° in a minute. The swing
> frequency is about 5.48 rad/s and drops slightly at larger swings, exactly as pendulum theory
> predicts, far above the 2.51 rad/s of the simulated pendulum (dashed). On the held-out square
> input, the fitted cart model follows the measured cart within about a centimetre. In the staircase,
> the cart moves at every pulse level from 0.15 V upwards, and towards −x already at 0.10 V, well
> below the simulation's start threshold (dashed, 0.325 V).
>
> **What it means.** The recordings are clean and the rig is now characterised: a short, almost
> undamped pendulum on a cart that is stronger and less sticky than the simulations assumed. These
> numbers, not the 33-936S values of §2.3, describe this rig.

#### 12.5.4 The models on the rig data

`python experiments/run_rig_evaluation.py --data data/rig --models A B C D E` replays every model on
the ten identification runs (three free swings, three two-tone, three fading, the mass step), one
seed each, with the amplifier gain of 8 N/V from `metadata.txt`. Each model is then frozen after
each run (except the mass step) and predicts the four held-out runs 0.5 s ahead. No run diverged.
The velocity reference is a zero-phase fit of the recording (§12.4). Its own error is about
0.002 rad/s on the free swings, two-tone runs and mass step, and about 0.004 rad/s on the fading
runs. Velocity differences between models smaller than that are ties.

**What the structured models get on the rig.** Run with their simulation settings, the
Euler–Lagrange models were the worst on the rig. Seven things the simulated plant does not have, or
that its settings did not allow, were found in the recordings and added as options that are off in
simulation, so §11 is unchanged (all 210 runs rerun on 7 Nov 2026, identical to round-off). §11.8
runs E with these options on the simulated scenarios:

1. **The pendulum's real frequency** (D, E). Both models scale their gravity parameters by an assumed
   ω² (`gravity_scale`, default 5 s<sup>−2</sup>, close to the simulated pendulum's 6.3); this pendulum's is about
   30 s<sup>−2</sup>. With the wrong scale both failed even on the free swings. D takes the scale from
   `pendulum_natural_frequency_rad_s = 5.478` in `metadata.txt`. E learns it (`gravity_scale_auto`, §10.8):
   it starts from the simulation's 5, reads ω² off the pendulum's own stack once the gravity columns
   are pinned there, re-sets the scale when that value is steady and outside ±20 % of the current one,
   and at the first re-set restarts its parameters from the prior, to be re-learned from the stacks in
   the new units. On the rig it re-set the scale after 7–8.5 s, to 30.0–30.9 s<sup>−2</sup> on the driven and
   fading runs (from the measured frequency: 30.0) and 21–26 s<sup>−2</sup> on the free swings, with the same
   accuracy as the measured value. A larger scale makes E's instantaneous law stiffer, so its gain
   follows the scale, 20 × 5/`gravity_scale` (3.3 at 30). D cannot learn the scale: its pendulum inertia
   may depend on the angle (§10.2), so its stack's ratio is not ω².
2. **A constant force on the cart** (`constant_force`, B, D, E; §9.2). The cart fit of §12.5.3 shows a
   steady push towards −x of about 0.12 m/s², as from a track tilted by about 0.7°. With the cart
   position cyclic, no term of the original models could represent it.
3. **The drive's own friction compensation** (`command_sign_force`, B, D, E; §9.2). Adding a term along
   sign(<i>u</i>) to the cart fit of §12.5.3 raises its <i>R</i>² from 0.875 to 0.950 on the training runs
   (0.81 to 0.85 on the held-out runs, fitted separately), with a size of about 0.08 V, close to the
   Feedback DAC block's default of 0.1 V. A motor lag or delay does not improve the fit. The size
   <i>k</i><sub><i>u</i></sub> is projected onto <i>k</i><sub><i>u</i></sub> ≥ 0: a drive compensates along the command, never against it
   (unconstrained, E learned −0.6 N on the fading runs, where the cart sticks at small commands).
4. **Leakage of E's cart inertia towards its prior** (`leakage`, §10.8), σ = 1 s<sup>−1</sup>, in the weakly
   excited directions only. On the free swings the cart barely moves, so the data say nothing about
   its mass, and E's instantaneous law let it drift to the positive-definiteness floor (0.05 kg); its
   held-out cart predictions were then useless.
5. **An inertia margin that admits this pendulum** (E, `eps_M` = 0.02). The projection keeps
   <i>M</i> ⪰ ε<sub><i>M</i></sub><i>I</i>, with ε<sub><i>M</i></sub> = 0.05 sized for the simulated pendulum (<i>I</i> + <i>ml</i><sup>2</sup> = 0.129). This
   pendulum's <i>I</i> + <i>ml</i><sup>2</sup> is about 0.03 (E now identifies 0.029–0.047), so the true parameters were outside
   the feasible set.
6. **No change detection on the rig** (D, E). The detector, tuned in simulation, purged the stacks twice
   in a run in which nothing changed; with the smaller inertia margin, E then diverged on one
   two-tone run. The stapler step is too small to detect anyway (§12.5.2).
7. **The coupling from the pendulum's own equation** (E, `coupling_from_unactuated`, §10.8). D and E
   normalize the pendulum row by its inertia <i>J</i> and take the coupling <i>m</i><sub>12</sub>(θ) from the cart row
   (§9.4). On the rig the cart row cannot carry it: the pendulum's reaction is a small force next to a
   2.6 kg cart, its friction and the drive, and with only that E's coupling stalled or came out wrong
   (−0.3 to 3.5 m<sup>−1</sup> over the driven runs, true 3.06). The pendulum's equation pins the coupling's
   shape well, up to the scale <i>J</i>, and the cart's equation can still give that one scale. With the
   option, the pendulum stack fits every ratio <i>c</i>/<i>J</i> of its row (coupling included) and the cart
   stack, with its coupling columns written as <i>J</i> times those ratios, fits the cart parameters and <i>J</i>;
   both are linear least squares with the blend of §10.3. It takes over once the pendulum stack holds
   information along the coupling (Schur complement above λ = 0.01): 10<sup>−4</sup>–10<sup>−1</sup> on the driven runs,
   10<sup>−12</sup> on the free swings, where the cart does not move and the cart row keeps the coupling. A test
   that motivated it: frozen at parameters fitted offline to each driven run, E's observer reaches
   0.019–0.025 rad/s, so the model structure was never the limit; E's learning was.

Tried and not kept: holding E's cart inertia independent of the angle (it fixed the cart mass but
cost velocity accuracy on every driven run); a rig-derived inertia prior (0.03 instead of 0.2 for the
pendulum; with the gains tuned at 0.2 it broke E's free swings); a looser novelty gate for the
pendulum stack (on the fading runs the hanging pendulum's offset dominated every window, and the gate
rejected 1170 of 1193; with the learned gravity scale this no longer matters); a larger instantaneous
gain for D (6 halves its two-tone error but blows up on one free swing; 20 diverges); a lower rank
gate for D (the stacks' solution is then physically wrong); tying the coupling to gravity, which holds
exactly for any rigid pendulum (the potential's coefficients are <i>g</i> times those of <i>m</i><sub>12</sub>): it broke the
free swings and held-out predictions (item 7 gets the coupling from the data instead). For B, see
"What is left" below. B keeps the two forces, which change its results by less than 1 %.

Pendulum-velocity error against the reference, second half of each run, median per run type
[rad/s]; "sim." are D and E with their simulation settings:

| Trained and scored on | A | B | C | D | E | D, sim. | E, sim. |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Free swing (×3) | 0.0345 | 0.0235 | 0.0112 | 0.0130 | **0.0102** | 0.209 | 0.089 |
| Two-tone (×3) | 0.0467 | 0.0724 | **0.0182** | 0.1101 | 0.0197 | 0.169 | 0.111 |
| Fading (×3) | 0.0120 | 0.0122 | 0.0112 | 0.0125 | **0.0109** | 0.012 | 0.010 |
| Mass step | 0.0464 | 0.0734 | 0.0195 | 0.1142 | **0.0155** | 0.186 | 0.112 |

A's free-swing median hides a failure. On free swing trial 2, A reaches 0.84 rad/s with the seed
used here, and 0.76–1.08 rad/s over three seeds; on trial 3, two of three seeds fail too (0.63 and
0.67). The cause is the cart position in A's network input: on a free swing the cart moves less than
1 mm, so the input normalisation scales x by about 975 per metre. Without x (A-x), trial 2 gives
0.035–0.057 rad/s in every seed (§11.5).

Held-out prediction, 0.5 s NMSE of the pendulum angle, median over the four held-out runs, by the
run the model was trained on (1 = no better than predicting the mean):

| Trained on | A | B | C | D | E | D, sim. | E, sim. |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Free swing | 28 | 0.52 | 16 | **0.51** | **0.51** | 0.37 | 43 |
| Two-tone | 0.32 | 0.50 | 0.20 | 0.33 | **0.019** | 1.35 | 0.46 |
| Fading | 1.09 | 1.11 | 0.59 | 1.27 | **0.012** | 1.40 | 0.15 |

The cart side, trained on the two-tone runs (the only training runs in which the motor drives the
cart steadily):

| | A | B | C | D | E |
|:---|---:|---:|---:|---:|---:|
| Cart-velocity error [m/s] | 0.0099 | 0.0171 | 0.0037 | 0.0190 | **0.0033** |
| Held-out 0.5 s NMSE of the cart position | 0.037 | 0.045 | 0.033 | 0.080 | **0.005** |
| Held-out one-step NMSE of the cart acceleration | 0.58 | 0.70 | **0.48** | 1.35 | 0.51 |

![Rig evaluation](figures/rig/rig/summary.png)

**Figure 29.** The five observers on the 6 Nov 2026 recordings, B, D and E with the rig settings
above. Left: pendulum-velocity error against the zero-phase reference, second half of each
identification run. Right: 0.5 s prediction error of the pendulum angle on the four held-out runs, for
each model frozen after each identification run. Bars are medians; whiskers span min to max; log
scales.

> **What it shows.** E has the smallest median velocity error (0.0122 rad/s, against C's 0.0132),
> and its worst run is 0.027 rad/s; D's whiskers still reach 0.11. On held-out prediction E's median
> is 0.019, against 0.53 for B and D, 0.66 for C and 1.3 for A.
>
> **What it means.** On velocity, E and C are the two best observers, and the gap between them
> (0.001 rad/s) is smaller than the reference's own error (about 0.002 rad/s, §12.4), so they are
> tied. E is clearly ahead only on the mass step. A, B and D are clearly behind on the driven runs.
> On prediction, which needs no velocity reference, E is the best by far: it predicts unseen inputs
> about 30 times better than any other approach, with its parameters in physical units. The ranking
> of §11 held in simulation because the simulated plant was exactly the structured models' own
> equations; on the rig E needed the changes above to keep it.

**What the evaluation shows**

- **Velocity estimation.** E is best on the free swings (0.0102 against C's 0.0112), the fading runs
  (0.0109 against 0.0112) and the mass step (0.0155 against 0.0195); with the simulation's settings it
  had 0.09–0.11 there. On the two-tone runs C is still best, 0.0182 against E's 0.0197 (0.0271, 0.0190
  and 0.0197 on trials 1–3, against C's 0.0182, 0.0166, 0.0182); the low-amplitude trial 1 (0.25 V) is the
  only run where the gap is large. A, B and D stay at two to six times C's on the driven runs. For the
  cart velocity E is best on the driven runs (0.0030–0.0033 m/s against C's 0.0037–0.0044).
  The velocity reference's own error (about 0.002 rad/s, and 0.004 rad/s on the fading runs; §12.4)
  sets what these numbers can resolve:
  - **Ties between E and C:** the free swings (gap 0.0010), the fading runs (0.0003), the two-tone
    median (0.0015) and two-tone trial 3 (0.0015). Two-tone trial 2 (0.0024) is at the edge of the
    reference's error.
  - **Clear differences:** the mass step (E ahead by 0.004), two-tone trial 1 (C ahead by 0.009),
    the gap from E and C to A, B and D on the driven runs, and E's simulation settings (0.09–0.11)
    against its rig settings.
- **Held-out prediction.** Trained on a two-tone run, E predicts the pendulum angle 10 times better
  than C (0.019 against 0.20; 0.008 and 0.015 after trials 2 and 3), the pendulum acceleration best
  (0.15 against C's 0.27), and the cart position seven times better (0.005 against 0.033); trained on a
  fading run, 50 times better (0.012 against 0.59). By held-out input: 0.001 on the multisine, 0.013
  on the chirp, 0.028 on the square wave, 0.063 on the pulse train (C: 0.63, 0.38, 0.40, 1.7). Trained
  on a free swing, where the cart barely moves, no model can learn the cart or the coupling.
- **Identified parameters.** E, after the driven and fading runs: coupling at the hanging position
  −<i>m</i><sub>12</sub>(π)/<i>J</i> = 3.11–3.14 m<sup>−1</sup> (from the measured frequency, ω²/<i>g</i> = 3.06; 2.41 after the low-amplitude
  two-tone trial 1); swing frequency 5.47–5.51 rad/s (measured 5.48; 5.01 after trial 1, 5.39–5.44 from
  the free swings); <i>J</i> = <i>I</i> + <i>ml</i><sup>2</sup> = 0.029–0.047 kg m²; cart and pendulum mass 2.30–2.69 kg (manual
  2.63); drive compensation 0.40–0.73 N (the DAC block's default 0.1 V × 8 N/V = 0.8 N); constant
  force 0.39–0.58 N towards −x. Only the coupling at θ = π is meaningful: near the hanging position the
  constant and cos θ features of <i>m</i><sub>12</sub> are nearly collinear, so the printed <i>ml</i> (the cos θ coefficient
  alone) is not. D's identification hardly leaves its prior: its concurrent learning never switches
  on, because λ<sub>min</sub> of its stacks stays just below the gate of 10<sup>−4</sup>.
- **Mass step.** For every model, the error on run7 lies within or just outside the range of run4
  trials 2–3 (same input). A stapler at the bob leaves the swing frequency almost unchanged
  (§12.5.2), so no detection is the expected outcome, not a model failure; the step should be judged
  on the identified pendulum mass and coupling, which needs the stapler's weight.
- **Velocity noise against the rig's filter.** The rig's controllers estimate velocities with a
  dirty derivative <i>s</i>/(τ<i>s</i> + 1), which we apply to the same encoder signals (forward Euler,
  1 kHz).
  - **The metric.** "Noise above 10 Hz" is computed on the velocity *estimate* itself, not on its
    error. The estimate is passed through a 4th-order Butterworth high-pass at 10 Hz, run forward and
    backward so it adds no phase shift (`filtfilt`). The figure is the RMS of what remains, over the
    whole run from 0.1 s.
  - **Why it measures noise.** The pendulum swings at 0.87 Hz, and the zero-phase reference itself
    has only 0.5–0.7 mrad/s above 10 Hz. So what an estimate has above 10 Hz is essentially noise.
  - **The runs.** Five: free swing trial 1, two-tone trial 2, fading trial 1, and the held-out square
    and chirp runs.

  | Pendulum velocity | Above 10 Hz [mrad/s] | Chattering ratio (§4.2) |
  |:---|---:|---:|
  | Dirty derivative, τ = 0.02 s | 30–45 | 13–18 |
  | Dirty derivative, τ = 0.05 s | 12–18 | 5–7 |
  | Observers | 0.7–1.9 (A: 9 on a free swing) | 1.0–1.6 |

  - **The low ends** (30 and 12 mrad/s) are the fading run, where the pendulum barely moves.
  - **The cart.** While the cart stands still, the filter's cart velocity is exactly zero, and the
    observers add about 2 mm/s above 10 Hz.
  - **Limits.** These are offline replays with the pendulum hanging; inside a balancing loop the
    result was measured later (§12.6). Both measurements come from
    `python experiments/run_rig_noise_lag_tracking.py`.

**Lag, bias and noise on the rig.** The total velocity error against the reference splits into two
parts, using a zero-phase 4th-order Butterworth low-pass at 10 Hz:
- **below 10 Hz:** lag, gain error and model error;
- **above 10 Hz:** noise.

The two parts add in quadrature. The reference's own error, about 2 mrad/s (4 on the fading runs,
§12.4), lies mostly below 10 Hz. Pendulum velocity, second half of each run, median per run type;
each cell is total (below 10 Hz / above 10 Hz) in mrad/s:

| | Free swing | Two-tone | Fading | Mass step |
|:---|---:|---:|---:|---:|
| Dirty derivative, τ = 0.02 s | 126 (117 / 45) | 61 (41 / 44) | 16 (9 / 12) | 63 (44 / 44) |
| Dirty derivative, τ = 0.05 s | 289 (289 / 18) | 100 (98 / 18) | **8.8** (6.7 / 5.0) | 109 (107 / 18) |
| A | 34 (33 / 11) | 47 (47 / 1.4) | 12.0 (11.8 / 1.7) | 46 (46 / 1.5) |
| B | 24 (24 / 1.1) | 72 (72 / 1.1) | 12.2 (12.1 / 1.7) | 73 (73 / 1.2) |
| C | 11.2 (11.0 / 1.1) | 18.2 (17.9 / 1.7) | 11.2 (11.1 / 1.3) | 19.5 (19.2 / 1.7) |
| D | 13.0 (12.9 / 1.1) | 110 (110 / 1.1) | 12.5 (12.3 / 1.7) | 114 (114 / 1.2) |
| E | 10.2 (10.1 / 1.1) | 19.7 (19.4 / 2.1) | 10.9 (10.8 / 0.9) | 15.5 (15.2 / 2.3) |

Gain (the slope of the estimate regressed on the reference; 1 is the right size) and lag (the
cross-correlation peak within ±200 ms; positive means the estimate lags):

| | Free swing | Two-tone, mass step | Fading |
|:---|:---|:---|:---|
| Dirty derivative, τ = 0.02 s | 0.99, 18 ms | 0.99, 16 ms | 1.00, 19 ms |
| Dirty derivative, τ = 0.05 s | 0.93, 47 ms | 0.93, 45 ms | 0.81, 40 ms |
| A, C, E | 1.00–1.01, 0 ms | 0.99–1.02, 0 ms | 0.60–0.72, 75–80 ms |
| B | 1.00, 0 ms | 1.07–1.08, 7–8 ms | 0.73, 79 ms |
| D | 1.00, 0 ms | 1.19–1.20, 15–16 ms | 0.75, 79 ms |

- **The dirty derivative's error is both lag and noise.**
  - With τ = 0.02 s it lags by 16–19 ms, which gives 41–117 mrad/s below 10 Hz, plus about
    44 mrad/s of noise.
  - With τ = 0.05 s the noise falls to 18 mrad/s, but the lag rises to 40–47 ms and the total error
    is larger, except on the fading runs.
- **The observers' error is almost entirely below 10 Hz.** Their noise part is 0.9–2.4 mrad/s (A:
  11 on the free swings), and their mean error is under 0.3 mrad/s.
  - C and E have no measurable lag on the swinging and driven runs, and gains within 1 % of 1.
  - D reads about 20 % high on the driven runs with 15–16 ms of lag, and B about 8 % high with
    7–8 ms. Those are model errors, not noise.
- **When the pendulum barely moves, the observers are not the best estimators.**
  - In the second half of the fading runs the pendulum swings by about ±1.2°, which is 6–7 encoder
    counts.
  - Every observer reads its speed 25–40 % low (gain 0.60–0.75) and 75–80 ms late, far outside the
    reference's error.
  - There, the dirty derivative with τ = 0.05 s has the lowest error, 8.8 mrad/s, against
    10.9–12.5 for the observers. The ties between E and C on the fading runs (above) are ties among
    estimators that all trail this filter.
- **On the 12 s held-out runs,** each observer's learning transient still dominates the second half
  (99–195 mrad/s), so those runs are not compared here.

**Position tracking on the rig.** The tracking error y − x̂<sub>1</sub> of the pendulum angle, second
half, median per run type [mrad]. One encoder step is 3.07 mrad:

| | Free swing | Two-tone | Fading | Mass step |
|:---|---:|---:|---:|---:|
| A | 2.27 | 6.42 | 0.80 | 5.94 |
| B | 1.85 | 13.29 | 0.82 | 13.46 |
| C | 1.85 | 2.20 | 1.00 | 2.14 |
| D | 1.73 | 16.83 | 0.85 | 17.61 |
| E | 2.06 | 2.45 | 5.78 | 2.03 |

- **C and E follow the measured angle to within about 2 mrad,** under one encoder step, on the
  swinging and driven runs.
- **A leaves about 6 mrad on the driven runs, and B and D 13–18 mrad,** consistent with their
  velocity errors.
- **E's 5.8 mrad on the fading runs** matches its attenuated velocity there.
- **The cart.** C and E track it to 0.2–0.3 mm on the driven runs, against 2–7 mm for A, B and D.

Lag, bias and tracking on the rig come from `python experiments/run_rig_noise_lag_tracking.py`,
with the rig settings above, seed 0, on all 14 runs.

**Friction on the rig: E's residual and the LSTM memories.** These are two claims the simulations
could not test, because the simulated plant has only viscous friction (§10.4, §13.2). The
recordings have real friction: the cart fit of §12.5.3, refitted on the two-tone and fading runs,
gives Coulomb terms of 0.43 m/s² towards +x and 0.31 m/s² towards −x. So the cart's acceleration
drops by 0.76 m/s² when its velocity crosses zero. Both tests below use the rig settings above and
seed 0, and come from `python experiments/run_rig_friction_tests.py`.

*E's friction residual* (`residual=True`, §10.4), against E as above, on the ten identification
runs. Pendulum-velocity error is over the second half of each run, median per run type [rad/s]:

| | Free swing | Two-tone | Fading | Mass step | Held-out 0.5 s θ NMSE, trained on two-tone / fading |
|:---|---:|---:|---:|---:|---:|
| E | 0.0102 | **0.0197** | 0.0109 | **0.0155** | **0.014** / **0.013** |
| E + residual | **0.0078** | 0.0206 | **0.0107** | 0.0160 | 0.022 / 0.016 |

- **On the cart it learns almost nothing.** Its force is 0.007–0.020 N RMS, 1–2 % of the cart's
  Coulomb friction of about 0.8–1.1 N. The residual is a velocity-proportional damping whose gain
  an LSTM adapts, so a friction that jumps at zero velocity is hard for it to represent. E's explicit
  friction terms (§9.2, §12.5.4 item 3) already carry the cart friction.
- **On the free swings the error falls by 17–27 %, but not through friction.** The residual's
  pendulum torque there is 0.009–0.015 N·m RMS. The pendulum's real damping, from the measured
  ζ = 0.0009–0.0017 and <i>J</i> = 0.03–0.047 kg·m², is 0.0003–0.0013 N·m, so the residual torque is
  10–30 times larger. It absorbs some other model error, which the observer's feedback then corrects.
- **On the driven runs it costs accuracy.** Velocity error is up to 5 % higher on the two-tone and
  mass-step runs and unchanged on the fading runs. Held-out prediction is 25–50 % worse.
- **On the staircase and the held-out pulse train, the runs where the cart starts and stops most,
  it does not help either.** With these runs used for identification, the pendulum-velocity error
  is 6 % higher on the staircase (0.048 → 0.051 rad/s) and unchanged on the pulse train
  (0.1301 → 0.1302). On the other three held-out runs it is within ±1 %; these runs last only 12 s, so
  their errors include E's learning transient. After training on any of these five runs, the 0.5 s
  angle prediction of the held-out runs is 34–52 % worse with the residual.
- **Verdict.** The residual stays off. On this rig, explicit Coulomb and drive-compensation terms
  model the friction; the residual does not.

*Whether a recurrent memory learns the friction* (§13.2). A and C have LSTM memories; E, without a
residual, has none and serves as the reference. In each direction alone the cart's friction is
0.31–0.43 m/s², and across a reversal the acceleration jumps by their sum. Each model was trained on
the three two-tone and the three fading runs, then tested four ways:

1. **Probe.** The frozen model's cart acceleration with the pendulum hanging and still, at cart
   velocities ±0.01 m/s, with the memory settled at each point and averaged over commands of 0 to
   ±0.4 V.
2. **Error split.** The observer's velocity error while the cart reverses (|<i>ẋ</i>| < 0.01 m/s) and while it
   moves (|<i>ẋ</i>| > 0.03 m/s).
3. **Memory held.** Held-out prediction with the memory held at its settled starting value.
4. **Memory off in the observer.** C's observer re-run with its LSTM memory held at zero, or frozen
   from 5 s on, on the two-tone runs, the staircase and the held-out pulse train. Its error is split
   into cart starts (from 0.05 s before to 0.15 s after the cart's speed rises through 0.01 m/s), cart
   stops (the mirror image), smooth motion and standstill.

| | Recordings | E | A | C |
|:---|---:|---:|---:|---:|
| Drop in cart acceleration across <i>ẋ</i> = 0 (±0.01 m/s) [m/s²] | 0.76 | 0.81–1.17 | 0.005–0.013 | −0.008 to 0.058 |
| θ̇ error on the two-tone runs, cart reversing / moving [rad/s] | | 0.0193 / 0.0188 | 0.0289 / 0.0457 | 0.0174 / 0.0170 |
| ẋ error on the two-tone runs, cart reversing / moving [m/s] | | **0.0038** / 0.0033 | 0.0124 / 0.0096 | 0.0071 / 0.0033 |

Held-out one-step NMSE (median over the four held-out runs and six training runs), normal memory → memory held:

| | <i>ẍ</i> | θ̈ |
|:---|:---|:---|
| A | 0.66 → 0.79 | 0.62 → 0.82 |
| C | 1.02 → 0.94 | 0.50 → 0.83 |
| E (no memory) | 0.49 | 0.15 |

Test 4, the observer's θ̇ RMSE from 5 s on [rad/s]. "At starts" is the cart-start phase on two-tone
trials 2 / 3, which covers about 10 % of their samples:

| | Two-tone, trials 1 / 2 / 3 | Staircase | Pulse train | At starts |
|:---|:---|---:|---:|:---|
| C | 0.0257 / 0.0302 / 0.0281 | 0.0723 | **0.1036** | 0.0556 / 0.0524 |
| C, memory off (held at zero) | **0.0238** / **0.0222** / **0.0212** | **0.0635** | 0.1038 | 0.0320 / 0.0314 |
| C, memory frozen from 5 s | 0.0275 / 0.0319 / 0.0288 | 0.0671 | 0.1206 | 0.0487 / 0.0490 |
| E | 0.0466 / 0.0298 / 0.0331 | 0.0717 | 0.1803 | 0.0322 / 0.0376 |

A has 0.074–0.082 rad/s on the two-tone runs and fails on the staircase (0.80 rad/s).

- **The LSTM models have no friction step.** Their acceleration changes by 13 to more than 100 times less than
  the recordings' 0.76 m/s² across zero velocity, and the change at ±0.005 m/s is half that at
  ±0.01 m/s, so it is a straight line through zero, not a step. After the two-tone runs C's slope is
  steeper than the fitted viscous friction (1.3–2.5 against 0.87 s<sup>−1</sup>), a smooth stand-in for
  the Coulomb step. E's model has the step: 0.81–1.17 m/s².
- **C's lead over E is not where friction acts.** On the two-tone runs C is about 10 % ahead of E
  on θ̇, by the same margin whether the cart reverses or moves. The cart reverses in only 2.6 % of
  the samples. At reversals E estimates the cart velocity best: 0.0038 m/s against C's 0.0071.
- **The memories carry pendulum information, not cart friction.** Holding the memory worsens the
  pendulum predictions (θ̈ NMSE 0.50 → 0.83 for C), but not the cart predictions: C's <i>ẍ</i> NMSE is
  slightly better with the memory held. Neither black box predicts the cart acceleration well: its
  NMSE is 0.66–1.02, where 1 is no better than predicting the mean.
- **Switching C's memory off makes C better, not worse.** Its error falls 7–27 % on the two-tone
  runs and 12 % on the staircase, and is unchanged on the pulse train. The largest gain is at cart
  starts: 0.052–0.056 → 0.031–0.032 rad/s on trials 2–3. Freezing the memory from 5 s on lands in
  between. Where friction acts, the memory adds error.
- **By phase, E beats C where friction acts and loses in smooth motion.** On two-tone trials 2–3, at
  cart stops E has 0.016–0.018 rad/s against C's 0.021–0.026. In smooth motion, about 80 % of the
  samples, it has 0.031–0.034 against C's 0.024–0.026. (These errors run from 5 s on, so they include
  E's learning before the second half scored above.)
- **Verdict.** On this rig the recurrent memories did not learn the friction. C's frozen model has
  no friction step, its memory carries pendulum information, and with the memory switched off C's
  observer is more accurate, above all when the cart starts moving. Where C beats E, it is in smooth
  motion, not friction.

**What is left.**

1. **E on the two-tone runs.** On trials 2–3, E is 8 % behind C by gaps of 0.0015–0.0024 rad/s, which
   are within or at the edge of the reference's own error (§12.4). On the low-amplitude trial 1 it is
   50 % behind, a real gap of 0.009 rad/s, and the coupling comes out at 2.41 instead of 3.1. Static friction is ruled out as a cause: in the
   second half of trial 2 the cart stands still only 3 % of the time, and no model's error is larger
   near the cart's starts and stops.
2. **B is not fixed.** The cause is found: B's adaptation is the instantaneous Lyapunov law alone, and
   that law cannot identify the coupling from these data. E with its stacks switched off, which leaves
   the same kind of law on E's structure, learns 0.16–0.19 m<sup>−1</sup> (true 3.06) and has 0.085–0.096 rad/s on
   the driven runs, worse than B's 0.07; B's −0.1 to −0.3 m<sup>−1</sup> is the same failure. E gets the
   coupling only through its stacks (item 7). Three repairs were tried on B, none kept: one angle
   harmonic instead of two (0.13–0.17 rad/s on the driven runs), an inertia margin of 0.01–0.02 (4–5 %
   better on the driven runs, worse on the free swings), and a replay buffer of recorded accelerations
   with a gradient step on them, as C adds to A. Replay gives the coupling the right sign (+0.2 to
   +1.4 m<sup>−1</sup>) but not its size, and B's error stays at 0.05–0.09 rad/s, because B's gravity parameters
   have no units scale (its pendulum frequency stays near 2.4 rad/s) and its pendulum inertia stays at
   0.13–0.2. Giving B those would turn it into E, which is B's structure with D's stacks.
3. **D:** its concurrent learning never switches on with these data, and it cannot learn the gravity
   scale (item 1).
4. The data are closed-loop: the logged command contains the centring loop's reaction to the cart
   position.
5. **Claims these recordings cannot test.** They need further sessions:
   - **Large swings.** Every run stayed near hanging, with a largest swing of about ±31°. The
     swing-through results (S2: D's near-exact identification from rich data, §11.4) are simulation
     only.
   - **Recovery from a plant change** (§11.3). The stapler step was too small to detect
     (§12.5.2), and change detection was off. Testing it needs a heavier, weighed mass fixed about
     halfway down the rod, where it changes the frequency.
   - **A balancing loop.** Every recording is an offline replay with the pendulum hanging. Whether
     the lower velocity noise improves stabilization (§1) needs closed-loop runs.
   - **The amplifier gain apart from the cart mass.** Only their ratio is identifiable (§12.5.3).
     Separating them needs the cart weighed.

**Caveats.** One seed per model and run; the run4 trial 1 amplitude differs from trials 2–3; the
rest run cannot give a noise floor for the angle, because the hanging pendulum never changed by a
single count, so the velocity reference's error was estimated separately (§12.4: about 0.002 rad/s,
and 0.004 rad/s on the fading runs), and it is as large as several of the gaps between E and C; and the evaluation's "breakaway" printout (smallest command while the cart moves) is
not meaningful with the centring loop, so the break-away voltages of §12.5.3 come from
`characterise_rig.py` instead.

#### 12.5.5 Automatic calibration

The rig settings of §12.5.4 were found by hand. `characterise_rig.py --calibrate` derives the
numerical ones from two short runs, one free swing and one drive run, and writes them into
`metadata.txt` as a block of `cal_` fields:

```bash
python scripts/rig/characterise_rig.py --calibrate run2_freeswing_trial2 run4_twotone_trial2
```

What it computes:

- **Pendulum** (free swing): natural frequency and damping ratio.
- **Cart** (drive run): the cart model of §12.5.3 with a term along the sign of the command, fitted
  while the cart moves. That gives the acceleration per volt α, the viscous and Coulomb friction, the
  constant force, the drive's compensation, and the pendulum's coupling.
- **Conversion to the observers' units.** M + m = `newtons_per_volt` / α, since only this ratio is
  identifiable. Each force is its fitted acceleration times M + m. The coupling gives ml, and
  ml g / ω² gives I + ml² (exact for any rigid pendulum).
- **Inertia margin.** ε<sub><i>M</i></sub> is half the smallest eigenvalue of the calibrated inertia
  matrix over all angles.

When the block is present, the evaluation uses its values instead of the hand-tuned ones:

- **Inertia margin** ε<sub><i>M</i></sub>: B, D and E.
- **Starting values of the friction and force terms:** B, D and E, each where the model has the term.
- **Natural frequency**, as D's gravity scale.

The structural options of §12.5.4 stay as they are (leakage, no change detection, the coupling from
the pendulum's equation). `data/rig/metadata.txt` has no `cal_` block, so the numbers of §12.5.4 are
the hand-tuned ones. Running the command on `data/rig` writes the block, and the evaluation then
switches to the calibrated values.

Two calibrated values are written for information but deliberately not used. Each failed a test:

- **The cart prior M + m.** With the calibrated 2.9 kg as its prior, D's cart mass ran away to
  11.7 kg on two-tone trial 2. Its held-out 0.5 s angle NMSE rose from 0.31 to 0.95. The prior also
  sets D's parameter units and row weights (§9.5), so it is not a neutral starting value. The default
  of 2.0 stays.
- **E's starting gravity scale.** Started at the calibrated 30 instead of learning it from 5, E never
  re-sets the scale, and so never restarts its parameters from the stacks (§12.5.4 item 1). On fading
  trial 1 its pendulum inertia then stayed at the prior of 0.2, and its held-out NMSE was 1.34
  against 0.012. E keeps learning the scale, which lands on the calibrated value anyway.

**Calibrated values**, against the hand-tuned settings and what E identifies:

| | Hand-tuned (E identifies) | Free swing + two-tone | Free swing + staircase |
|:---|:---|---:|---:|
| Natural frequency [rad/s] | 5.478 measured | 5.479 | 5.479 |
| α [m/s² per V] | 3.1–3.5 (§12.5.3) | 2.78 | **1.15** |
| M + m [kg] | prior 2.0 (2.30–2.69) | 2.88 | **6.93** |
| I + ml² [kg·m²] | (0.029–0.047) | 0.040 | **0.20** |
| ε<sub><i>M</i></sub> | 0.02 (E), 0.05 (B, D) | 0.0175 | **0.073** |
| Constant force [N] | starts at 0 (0.39–0.58) | 0.42 | 0.40 |
| Drive compensation [N] | starts at 0 (0.40–0.73) | 0.90 | 1.25 |
| Coulomb friction [N] | starts at 0 | 1.52 | 2.04 |

**The staircase cannot calibrate the cart.** Its pulses last 0.5 s and start as steps, so the motor's
own dynamics dominate them (§12.5.3). The fit gives α = 1.15–2.25 m/s² per V and a coupling of
0.065–0.089 m, depending on the smoothing window. A two-tone run gives 2.8–3.6 and 0.022–0.043 m,
consistent with the six driven runs together. The staircase does give the break-away voltages
(+0.15 V and below 0.10 V, as in §12.5.3).

**Rig results from the calibration** (B, D, E; the same evaluation as §12.5.4). Pendulum-velocity
error, second half, median per run type [rad/s], and held-out 0.5 s θ NMSE by training run:

| | Free swing | Two-tone | Fading | Mass step | Held-out, two-tone / fading |
|:---|---:|---:|---:|---:|:---|
| E, hand-tuned | 0.0102 | 0.0197 | 0.0109 | 0.0155 | 0.019 / 0.012 |
| E, free swing + two-tone | 0.0102 | 0.0197 | 0.0109 | 0.0156 | 0.019 / 0.012 |
| E, free swing + staircase | 0.0102 | 0.0349 | 0.0116 | 0.0329 | 0.073 / 0.030 |
| D, hand-tuned | 0.0130 | 0.1101 | 0.0125 | 0.1142 | 0.33 / 1.27 |
| D, free swing + two-tone | 0.0128 | 0.1074 | 0.0125 | 0.1118 | 0.29 / 1.27 |
| D, free swing + staircase | 0.0121 | 0.1066 | 0.0125 | 0.1113 | 0.29 / 1.27 |
| B, hand-tuned | 0.0235 | 0.0724 | 0.0122 | 0.0734 | 0.50 / 1.11 |
| B, free swing + two-tone | 0.0315 | 0.0697 | 0.0122 | 0.0704 | 0.58 / 1.07 |
| B, free swing + staircase | 0.0205 | 0.0757 | 0.0122 | 0.0772 | 0.46 / 1.05 |

- **From a free swing and a two-tone run, E reproduces the hand-tuned results.** Every median
  agrees to within 1 %, and the identified parameters are the same.
- **D improves slightly with either calibration.** Its two-tone error is 2–3 % lower and its held-out
  angle prediction after the two-tone runs 0.29 instead of 0.33. Its cart prediction is 7 times
  better (0.5 s NMSE of the cart position 0.011 against 0.080). D's concurrent learning never switches
  on with these data (§12.5.4), so its constant force and drive compensation stay at their
  calibrated starting values (0.42 and 0.90 N), where the hand-tuned D kept them near zero.
- **B moves with the margin, as in §12.5.4.** With the two-tone calibration's ε<sub><i>M</i></sub> = 0.0175
  instead of its 0.05, B is 4 % better on the driven runs and 34 % worse on the free swings. The
  staircase calibration's 0.073 has the opposite effect.
- **From the staircase, E does not match.** Its ε<sub><i>M</i></sub> = 0.073 lies above the real
  pendulum's inertia, so the true parameters are outside E's feasible set again (§12.5.4 item 5). E's
  I + ml² is pinned at 0.078–0.087, its two-tone error is 77 % higher, and its held-out prediction
  4 times worse.
- **Verdict.** Calibrate from one free swing and one two-tone run, and use the staircase only for
  the break-away voltages. The automatic calibration then replaces the hand-tuned numbers without
  loss for E, with a small gain for D, and with B's known margin trade-off.


### 12.6 The observer in the rig's loops (26 Nov – 2 Dec 2026)

After the 6 Nov recordings, the frozen Approach-E observer was run **live on the lab PC** and put
**inside the rig's control loops**. The step-by-step account of the four lab sessions is
[RIG_GUIDE.md](RIG_GUIDE.md): models, procedures, every command and every incident. This section
gives the results.

#### 12.6.1 The frozen observer on the lab PC

- **Why frozen.** E's online learning cannot run under MATLAB R2009a's Real-Time Windows Target.
  Its observer equations, however, can, with the 17 model parameters E learned on
  `run4_twotone_trial2`.
- **The rigid-pendulum form.** The parameters are exported in this form (m<sub>12</sub> = ml cos θ),
  identical to the learned model at the hanging position. As learned, the coupling was almost zero
  upright, and balancing failed in simulation.
- **The port.** `scripts/rig/obs_step.m` (an Embedded MATLAB function, 1 kHz, forward Euler) matches
  the Python observer to 10<sup>−12</sup>.
- **Live checks.** On the rig, every logged run reproduces the Python observer to within
  10<sup>−7</sup> (`frozen_observer.py --compare`).
- **One fault, now guarded.** The first live run (26 Nov) output NaN after 62 samples. The version
  since then has input and parameter guards, its own tanh, a rollback of non-finite steps and a fault
  flag. It ran more than 700,000 samples without a single flag. A live test with NaN parameters
  confirmed that the flag is really logged.

#### 12.6.2 Hanging pendulum: centring loop and swing damping

- **Controller:** u = u<sub>exc</sub> − 1.5 <i>x</i> − 2.0 <i>v<sub>x</sub></i> + <i>K</i><sub>θ</sub> <i>w</i><sub>θ</sub>.
- **The two velocity sources:** the rig's dirty derivative s/(0.02 s + 1), or the observer, chosen
  by a switch.
- **Method:** each run was first done with the observer in shadow (logged, not used), then with it in
  control. The swing runs of 30 Nov were started with the pendulum still swinging, which shifts the
  encoder zero, so they were repeated on 1 Dec. The numbers below are from the clean runs.

| Run | Dirty derivative | Frozen E observer |
|:---|:---|:---|
| Centring loop, two-tone: pendulum-rate error | 57 mrad/s, 16 ms lag | **19 mrad/s, no lag** |
| Centring loop: command chatter (RMS of the change per ms) | 3.39 mV/ms | **0.53 mV/ms (6.4× lower)** |
| Centring loop: cart travel, peak-to-peak | 0.369 m | 0.366 m |
| Damping, <i>K</i><sub>θ</sub> = 0.2: 12° → below 5° | **7.9 s** | 11.0 s |
| Damping, <i>K</i><sub>θ</sub> = 0.4: 12° → below 5° | 5.9 s | 6.0 s |
| Damping, <i>K</i><sub>θ</sub> = 0.4: swing left after 40 s | **1.3°** | 3.7° |
| Damping: command chatter | — | **18–23× lower** |
| Large swing to 123°: pendulum-rate error | 226–498 mrad/s | **27–62 mrad/s (about 1 % of the rate)** |

![Swing damping](results/rig_2026-12-01/damping.png)

**Figure 30.** Swing damping on the rig, 1 Dec 2026: the peak swing angle after each release, on a
log scale, with the dirty derivative (dashed) or the observer (solid) in the damping loop, at
<i>K</i><sub>θ</sub> = 0.2 and 0.4. Each pair was recorded in the same session, started with the
pendulum hanging still.

> **What it shows.** Down to about 5° the two sources damp the swing at a similar rate. At
> <i>K</i><sub>θ</sub> = 0.4 the observer's swing then stops decaying at about 3.7°, while the dirty
> derivative's keeps falling to about 1.3°. At <i>K</i><sub>θ</sub> = 0.2 the observer is slower
> throughout.
>
> **What it means.** The observer damps a little more weakly than the dirty derivative, as the
> closed-loop simulation predicted. The likely reason is the cart's static friction. The dirty
> derivative's noise keeps shaking the cart loose; the observer's smooth command is too small at small
> swings to move it. The observer's real gain is the 18–23× quieter command.

#### 12.6.3 Upright balancing in the vendor's controller

The vendor's balancing controller (PendStabPD), rebuilt offline from the logs to 10<sup>−7</sup> V,
is u = −25 θ − 0.1 ∫θ − 1.8 θ̇ + 8 <i>x</i> + 0.3 ∫<i>x</i> + 4 ẋ, active while |θ| ≤ 0.2 rad.
- **The swap.** A switch replaces its angle-rate term −1.8 θ̇ (a filtered derivative) with
  −1.8 × est4 from the frozen observer.
- **Run15:** caught on the vendor's derivative, then switched to the observer for 31 s.
- **Run16:** the observer in place from before the catch.

| 2 Dec 2026 | Vendor's derivative (run13–run15) | Observer, switched in (run15) | Observer from the catch (run16) |
|:---|:---|:---|:---|
| Angle wobble, std | 5.5–6.5 mrad | **3.8 mrad** | 4.6 mrad |
| Slow sway below 1 Hz, std | 5.0–6.0 mrad | **1.9 mrad** | 2.2 mrad |
| Fast wobble above 1 Hz, std | 1.9–2.1 mrad | 3.1 mrad | 3.9 mrad |
| Cart motion, std | 17–19 mm | **7.4 mm** | 12 mm |
| Command chatter above 10 Hz, RMS | 173–184 mV | **18 mV** | 19 mV |
| Command beyond ±2.5 V at the catch | 18–40 ms | – | **4 ms** |
| Settled within 20 mrad after the catch | 0.15–1.3 s | – | 1.1 s |

![Balancing with the observer](results/rig_2026-12-02/balance_obs.png)

**Figure 31.** Run15: the vendor's balancing controller, with its angle-rate term switched to the
frozen E observer for 31 s (shaded). The panels show the angle from upright, the cart position and the
command. The bottom panel zooms ±3 s around the switch.

> **What it shows.** With the observer, the slow sway of the angle and the cart's 3-s back-and-forth
> almost disappear, and the command loses most of its chatter. A short faster oscillation, within ±2
> encoder counts, appears at times. Switching in moved the angle by about 1°; switching back moved it
> by nothing visible.
>
> **What it means.** Balancing with the observer's rate is calmer by every measure the eye sees:
> 30–40 % less wobble, 2.6× less cart motion, 10× less chatter. The price is a small 2.5 Hz component,
> which raises the angle-rate RMS (46 against 25–28 mrad/s).

![The catch on the observer](results/rig_2026-12-02/run16.png)

**Figure 32.** The catch, from the moment the controller switches on: run16 (the observer's rate in
the angle term) against run15 (the vendor's).

> **What it shows.** With the vendor's derivative, the command jumps to −5 V for about 40 ms. Its
> derivative path starts from zero, so only the proportional term acts at first. With the observer,
> the rate term acts from the first sample, and the command stays near the ±2.5 V clip for 4 ms. Its
> first rebound is larger (0.13 against 0.08 rad), but both settle within about a second.
>
> **What it means.** The observer catches the pendulum even though it is still 0.46 rad and
> 0.43 rad/s off at that moment, after the hand lift it does not model.
>
> A simulation had predicted that this catch would fail. The cause was that it started the simulated
> observer with zeroed internal filter states. From the observer's real state, replayed from the
> recording, the simulation reproduces the catch: the command minimum is −2.58 V in both. It also shows
> the margin: the observer catch fails if the motor gives 11 N/V or more (measured 8–9). The vendor's
> derivative still catches at 16 N/V or more. So catching on the vendor's derivative stays the safer
> default.

#### 12.6.4 Online learning on the rig data

- **The test:** each model (A–E, plus E in its deployed rigid-pendulum form) was replayed offline on
  the vendor balancing run and on five 1 Dec swing runs.
- **The comparison:** frozen at its trained parameters, against learning online with its own law from
  the moment the controller switches on (or the pendulum is released). The command was clipped to
  ±2.5 V as on the rig. Details in `results/rig_2026-12-01/online_vs_frozen/README.md`.

![Online vs frozen](results/rig_2026-12-01/online_vs_frozen/online_vs_frozen.png)

**Figure 33.** Online vs frozen learning on rig recordings (offline replays). Top: the vendor
balancing run. The panels show pendulum-rate and cart-velocity errors frozen and with three ways of
starting the learning, and the parameter drift. Bottom left: the angle offset. Bottom right: the swing
runs, online error divided by frozen error, and the drift.

> **What it shows.**
> - **Frozen,** all models are equally good near upright (40–44 mrad/s, against the vendor
>   derivative's 120).
> - **Online,** A runs into its weight bound, and B and D get worse. C gains a little on the swing
>   runs (median 12 %) and nothing while balancing.
> - **E blows up within 1–5 s** when it restarts from its trained parameters with an emptied memory.
>   The learned inertia (<i>I</i> + <i>m</i><i>l</i><sup>2</sup> = 0.034 kg m², against the prior's 0.2) and the
>   gravity scale set in training (30, against 5) each raise the loop gain of its instantaneous law
>   about 6×, together about 40×, and with Ω = 0 nothing damps it; on run10, dividing that gain by 6 is
>   enough to keep it bounded. Started from its physics prior with an empty memory, as
>   in the swing-up training, E stays stable on the vendor run, the four run10 runs and swing-up
>   trial 1, but blows up on run11_largeswing_trial2 too. With its training memory kept, it is stable
>   on all six runs, but no better.
>
> **What it means.** On this rig's data, learning online after deployment does not pay. Keep the
> frozen E. Online learning does remove the deployed E's steady 2° angle offset. But the offset comes
> from the rigid-pendulum conversion, and it never reached the rate estimate the controller uses.
> To learn online anyway, keep E's memory together with its parameters. Restarting it from the prior
> is not enough: that blows up on the large swings of run11. Better, set `gain_norm="inertia"` (§10.9),
> which removes these divergences.
> An optional mitigation (`cold_start`, off by default) is on the unmerged branch
> `fix/approach-e-cold-start`.

#### 12.6.5 Verdict and limits

- **The verdict.** The frozen E observer works as a drop-in velocity source on the real rig, in the
  hanging loops and in upright balancing. It has no lag, and a quarter of the noise of the rig's
  derivatives. It also makes the command 6–23× quieter.
- **Its limits:**
  - slightly weaker swing damping at small amplitudes;
  - a small 2.5 Hz component while balancing;
  - a cart-velocity estimate no better than the derivative's when the cart is almost still;
  - less motor-gain margin when catching.
- **Lessons:**
  - The encoder zero is set when the model starts, so the pendulum must hang still at that moment.
  - The vendor's mask shows a cart gain of 3, where the logs prove 8.
  - Simulink's Saturation block defaults to ±0.5 V.
  - `run_rig_evaluation.py` scores each estimate 1 ms early, a small pessimism on fast swings. The
    later analyses align it.

---

## 13. Literature review and result cross-verification

This section reviews the published results the project builds on (§3). It checks their theory
and their claims against our own derivations and simulations, and points to the section where
each point is worked out in full.

### 13.1 Theory: points that need care

| Topic | Pitfall | Correct treatment |
|:---|:---|:---|
| Adaptation law in an observer | A law driven by <i>r</i> = <i>ė</i> + α<i>e</i>, as in the tracking controllers [3], [5], cannot be implemented in an observer: there <i>r</i> contains the unmeasured velocity error | Adapt on the measurable <i>e</i> = <i>x̃</i><sub>1</sub> + ν, as in [4]. The weight error is then dominated, not cancelled (§5.4) |
| Robust term | The observer injects sgn(<i>e</i>), so domination cannot be argued pointwise as if it were sgn(<i>r</i>) | RISE integral lemma [6] with an auxiliary <i>P</i>(<i>t</i>) ≥ 0 (§5.5) |
| Feedback coefficients | The feedback χ must match the Lyapunov function it is derived from | With the filter of [4] and an unweighted Lyapunov function, exact cancellation needs the coefficient (2 − α<sup>2</sup>); [4] prints (α<sup>2</sup> + 2), which leaves a bounded residual (§5.2–§5.3) |
| LSTM Jacobians | The output-gate Jacobian needs the factor (<i>z</i><sup><i>T</i></sup> ⊗ <i>I</i><sub><i>l</i><sub>2</sub></sub>) to have the right dimension | §6.2, checked against finite differences |
| Jacobian meaning | The Jacobian of the static map, with the memories held fixed, is an approximation of the true sensitivity | §6.2, caveat |
| EKF prediction | The covariance update needs the discrete transition, not the continuous Jacobian | $F_k \approx I + T_s\thinspace \partial f/\partial x\rvert_{\hat x_k}$, or integrate the Riccati equation between samples, as the continuous–discrete EKF of §4 does |
| High-gain observer noise | The noise gain depends on which state is estimated | For an <i>N</i>-th order HGO, the <i>i</i>-th state estimate carries noise gain <i>O</i>(ε<sup>−(<i>i</i>−1)</sup>) [12], [22], so the velocity estimate is <i>O</i>(1/ε). Peaking of the <i>i</i>-th state is also <i>O</i>(ε<sup>−(<i>i</i>−1)</sup>) |
| Pendulum inertia | (<i>I</i> + <i>m</i><i>l</i><sup>2</sup>)θ̈ means <i>I</i> is taken about the centre of mass | The simulated plant's <i>I</i> = 0.099 kg m² is the centroidal inertia (§2.3). The recorded rig's pendulum is not described by it: E identifies <i>I</i> + <i>m</i><i>l</i><sup>2</sup> = 0.029–0.047 kg m² (§12.5.4) |
| Benchmarks | [1], [4] and [5] all use a fully actuated two-link manipulator | The underactuated cart–pendulum raises issues those papers do not face: identifiability of unactuated rows (§9.4), rank attainability (§8.2), discretization (§6.4), input design (§11.5) |

### 13.2 Published claims, checked against our results

| Claim | What we measured, or what the sources show | Supported statement |
|:---|:---|:---|
| Weight projection eliminates peaking | Peak θ̇ error of 0.12–0.53 rad/s in 0.1–2 s for every learned observer, against steady RMSE of 0.009–0.07 rad/s (§11.3) | No *high-gain* peaking, since no gain is scaled up. A model-learning transient remains until the weights adapt. |
| Lyapunov analysis gives asymptotic (or exponential) convergence | Asymptotic only above the RISE gain bound, and every tuned configuration runs below it. No exponential rate follows from the analysis | Asymptotic under the gain condition; uniformly ultimately bounded as tuned (§5.5). |
| Persistent excitation gives exact identification | LSTM ideal weights are neither unique nor exact. Approach C's readout reaches only a neighbourhood of its least-squares fixed point (§8.8). Approach D identifies <i>M</i> + <i>m</i> and <i>ml</i> to within 1 % (§9.7) | Parameter errors converge to a neighbourhood that scales with the approximation error. Exact identification needs a realizable model and an attainable rank condition. |
| Recurrent memory learns and cancels friction | In simulation, not tested: dead-zone and stiction are off in every run. On the real rig's Coulomb friction (a 0.76 m/s² drop in cart acceleration across zero velocity), the frozen LSTM models A and C have no friction step: theirs is 13 to more than 100 times smaller, and linear through zero. Holding their memory worsens pendulum predictions, not cart predictions. With its memory switched off, C's observer is 7–27 % more accurate on the two-tone runs, most of all when the cart starts moving. C's velocity lead over E comes from smooth motion, not from starts, stops or reversals (§12.5.4, "Friction on the rig") | Not supported on this rig: the memories carry pendulum information, not friction. Explicit Coulomb terms (E) model the friction step. |
| Improvement over baselines | [4] reports 41.13 % lower RMS velocity error than a shallow RNN observer; [5] reports 33.76 % lower tracking error than a physics-informed DNN. Neither compares with a classical estimator. Here, a shallow RNN with the *exact* nominal model beats the black-box Lb-LSTM (§6.7.2) | The ranking depends on how much model knowledge the baseline has. |

---

## 14. Repository layout

### 14.1 Directory tree

```
├── README.md                     # this file
├── requirements.txt, pyproject.toml, pyrefly.toml, pyrightconfig.json
├── Adaptive Neural Network Observers Review.pdf
├── src/
│   ├── plant/                    # Feedback 33-936S plant, Jacobians, PCI-1711 sensor and actuator model
│   ├── baselines/                # dirty derivative, Butterworth, continuous-discrete EKF, shallow RNN
│   ├── utils/                    # RMSE, steady-state norm, peak, THD, chattering metrics
│   ├── simulation/               # LQR closed-loop testbed runner; open-loop rollout
│   ├── observers/                # the five observers (A-E) and their models
│   ├── adaptation/               # Jacobian engines and adaptation laws (A, B)
│   ├── concurrent_learning/      # history stacks, Savitzky-Golay smoother, non-PE scenarios (C, D, E)
│   ├── identification/           # frozen-model extraction, digital twin, A-vs-C predictor benchmark
│   ├── benchmark/                # shared-benchmark scenarios, model registry, warm start
│   └── rig/                      # loading and converting recordings from the real rig
├── experiments/                  # one validation script per approach, the shared benchmark, the rig evaluation
├── scripts/                      # baseline benchmark and plots, three-scenario plot, A-vs-C comparison;
│                                 # rig/: MATLAB input and export scripts for the real rig
├── tests/                        # 139 tests
├── data/rig/                     # the 6 Nov 2026 rig recordings and their metadata.txt (§12)
├── docs/                         # record of the rig session of 6 Nov 2026
├── figures/
│   ├── baseline_estimation_comparison.png
│   ├── approach_a/ … approach_e/ # figures of each approach's validation
│   ├── shared_benchmark/         # figures of §11
│   ├── comparisons/              # figures of §11.6 (A vs C)
│   └── diagrams/                 # Diagrams 1-14: .svg, editable .excalidraw, sources in src/*.json
└── results/                      # CSVs written by the experiments (not stored in the repository)
```

### 14.2 File map

**Testbed**

| File | Contents |
|:---|:---|
| `src/plant/pendulum_plant.py` | Feedback 33-936S nonlinear ODE plant and analytic Jacobians (§2) |
| `src/plant/sensor_noise.py` | PCI-1711 encoder noise, quantization, dead-zone and stiction (§2.1) |
| `src/baselines/classical_estimators.py` | Dirty derivative, Butterworth differentiator, continuous–discrete EKF, shallow dynamic RNN (§4) |
| `src/utils/metrics.py` | RMSE, steady-state norm, peak overshoot, THD, chattering ratio |
| `src/simulation/benchmark_runner.py` | LQR closed-loop testbed and excitation runner; `run_benchmark_comparison(custom_observers=...)` accepts any observer |
| `src/simulation/open_loop.py` | Open-loop plant rollout recording the commanded and net force and the true accelerations |
| `scripts/run_benchmarks.py`, `scripts/visualize_baselines.py` | Baseline benchmark table and Figure 1 |
| `tests/test_plant.py`, `test_sensor_noise.py`, `test_baselines.py`, `test_metrics.py` | 19 tests: dynamics, Jacobians against finite differences, energy, noise bounds, quantization, dead-band, estimator convergence, metric definitions |

**Approach A (§6)**

| File | Contents |
|:---|:---|
| `src/observers/blackbox_lstm.py` | `LbLSTMObserver`, `LbLSTMObserverConfig`: LSTM memory, auxiliary filter, feedback χ, Euler integration |
| `src/adaptation/jacobian_engine.py` | Weight layout, LSTM forward pass, explicit Φ′, fast Φ<sup>′<i>T</i></sup><i>e</i>, smooth projection, `LyapunovAdaptationLaw` |
| `src/identification/extract_model.py` | `freeze_observer`, `FrozenLbLSTM` (save/load), `LbLSTMDigitalTwin`, unseen test signals, MSE/NMSE scoring, CLI |
| `experiments/run_blackbox_validation.py` | Velocity validation, digital twin, seed robustness, Figures 2 and 4–6 |
| `scripts/generate_three_scenario_comparison.py` | Dirty derivative vs shallow RNN vs Lb-LSTM on S1–S3, Figure 3 |
| `tests/test_blackbox_lstm.py`, `test_jacobian_engine.py`, `test_extract_model.py` | 18 tests: filter identities and exact Lyapunov cancellation on the implemented vector field; Φ′ against finite differences; projection invariance; freezing, save/load, twin consistency |

**Approach B (§7)**

| File | Contents |
|:---|:---|
| `src/observers/pilstm_network.py` | Harmonic/random feature layer with analytic $\partial\rho/\partial q$; Cholesky inertia; Christoffel <i>Ĉ</i> and gyroscopic <i>S</i>; potential gravity; dissipative recurrent friction; optional rig forces (block X: constant cart force, force along the command); `PILSTMNetwork`; `PILSTMLayout` |
| `src/adaptation/pilstm_jacobian_engine.py` | Adjoint Jacobian-transpose products per block, including the second-order Christoffel term; explicit Φ′ for tests; Euclidean and kinetic metrics; `PILSTMAdaptationLaw` |
| `src/observers/pilstm_observer.py` | `PILSTMObserver`, `PILSTMObserverConfig`: same interface as `LbLSTMObserver`, plus physics diagnostics |
| `src/observers/physics_informed_lstm_observer.py` | Superseded residual-learning variant using the known nominal model; kept for reference only (§7.10) |
| `experiments/run_pilstm_validation.py` | Extreme-condition benchmark, plausibility audit, free swing, seeds, ablations, Figures 7–12 |
| `tests/test_pilstm.py`, `test_physics_informed_lstm.py` | 24 tests: finite-difference checks of features, $\partial\hat M/\partial q$ and all four blocks; SPD and skew-symmetry for random parameters; brute-force Christoffel; cyclic invariance; energy conservation; dissipativity; projection; starting values of the rig forces |

**Approach C (§8)**

| File | Contents |
|:---|:---|
| `src/observers/cl_lstm_observer.py` | `CLLbLSTMObserver`: dual-loop law, IMEX readout step, batched LSTM and Jacobian, Savitzky–Golay acceleration proxy |
| `src/concurrent_learning/point_history_stack.py` | C's point-regressor history stack with singular-value-maximizing recording. Kept separate from D's block-regressor stack because the interfaces differ |
| `src/concurrent_learning/scenarios.py` | Non-PE training commands, drift-cancelling initial states, unseen test suite of §8.9 |
| `src/identification/benchmark_predictor.py` | A vs C training, twin extraction, one-step and short-horizon metrics |
| `experiments/run_cl_validation.py` | Non-PE convergence study and predictor benchmark, Figures 13–15 |
| `tests/test_cl_lstm_observer.py`, `test_point_history_stack.py` | 23 tests: reduction to A with CL off, implicit step, convergence without excitation, monotone λ<sub>min</sub>, selection against FIFO |

**Approach D (§9)**

| File | Contents |
|:---|:---|
| `src/observers/el_linear_model.py` | Linear Euler–Lagrange model, all regressors, physical mapping, positive-definiteness projection; optional constant cart force and force along the command for a real rig |
| `src/observers/pi_icl_observer.py` | `PIICLObserver`: two-part stack estimate, rank gate, Newton-form CL, change detection; the learned gravity scale (`stack_omega_squared`, used by E) |
| `src/concurrent_learning/history_stack.py` | Block-regressor history stack with singular-value-maximizing recording (also used by E); column rescaling for a change of parameter units |
| `src/concurrent_learning/savitzky_golay.py` | Causal Savitzky–Golay smoother and differentiator |
| `experiments/run_d_validation.py` | 5-seed benchmark against A and B, identification, free swing, Figures 16–19 |
| `tests/test_pi_icl.py`, `test_history_stack.py` | 28 tests: true parameters reproduce the plant, ICL identity, identification and change detection, stack policy, the two rig force terms (structure, ICL identity, stack placement, starting values) |

**Approach E (§10)**

| File | Contents |
|:---|:---|
| `src/observers/hybrid_observer.py` | `HybridObserver`, `HybridObserverConfig`: damped blend step, own-coordinate freeze, optional residual, frozen twin; for the rig, the coupling from the pendulum's stack (`_coupled_update`) |
| `experiments/run_e_validation.py` | Three scenarios, B / D / E and the ablations, Figures 20–22 |
| `tests/test_hybrid.py` | 12 tests: blend algebra, frozen structure, dissipative residual, reduction to D, identification on small swings, inertia leakage; the rig options: stack rescaling, coupling from the pendulum's stack and its gate, learned gravity scale |

**Shared benchmark (§11) and rig data (§12)**

| File | Contents |
|:---|:---|
| `src/benchmark/scenarios.py` | S1–S3 and the held-out inputs H1–H4 |
| `src/benchmark/models.py` | Model registry (A, A-x, B, C, C-x, D, E), shared normalization, twin adapters, prediction metrics; optional gravity scale for D and E (§12.5.4); a rig calibration's starting values and limits for B, D and E (§12.5.5) |
| `src/benchmark/warm_start.py` | Significance-gated state injection (improvement 3) |
| `experiments/run_shared_benchmark.py` | The benchmark; CSVs in `results/shared_benchmark/`, Figures 23, 24 and 27 |
| `scripts/compare_a_c.py` | Approach A vs Approach C on the shared benchmark (§11.6), Figures 25 and 26 |
| `tests/test_shared_benchmark.py` | 8 tests: twin exactness with true parameters, x-free inputs, warm-start injection and gate |
| `src/rig/rig_data.py` | Metadata template and parser (including the automatic-calibration `cal_` fields), run-type keywords, unit conversion, resampling to 1 kHz, zero-phase reference derivatives |
| `experiments/run_rig_evaluation.py` | Sign checks, rest-run noise floor, dead-zone thresholds, velocity and prediction scoring, rehearsal data, summary figure; hand-tuned or calibrated settings (§12.5.5); `--out` results folder |
| `experiments/run_cart_position_ablation.py` | A and C with and without the cart position in the network input: velocity, gain, lag and noise on S1–S3 and the rig, cross-run prediction, invariance to shifted or shuffled x, a position-dependent cart-force check, and the full rig evaluation (`--rig-eval`) (§11.5) |
| `experiments/run_reference_accuracy.py` | Accuracy of the rig's velocity reference against a band-limited, re-quantized truth (§12.4) |
| `experiments/run_rig_noise_lag_tracking.py` | Rig: noise above 10 Hz and chattering ratio against the rig's filter; lag, bias and position tracking (§12.5.4) |
| `experiments/run_rig_friction_tests.py` | Rig: E's friction residual and the four LSTM-memory tests (§12.5.4) |
| `experiments/run_sim_position_tracking.py`, `experiments/run_e_rig_options_sim.py` | Simulation: position tracking (§11.2); E with its rig settings on S1–S3 (§11.8) |
| `experiments/analysis_common.py` | Shared definitions of those scripts: the filters, error split, lag, rig observer settings and the two timings (the 1 ms lead) |
| `tests/test_rig_data.py` | 7 tests: unit and sign conventions round trip, file checks, accuracy of the reference velocity, detection of a flipped sign convention, rest-run and dead-zone statistics, a full replay scored end to end, the automatic-calibration block of metadata.txt |
| `data/rig/metadata.txt` | Recording conditions of the 6 Nov 2026 session: units, signs, 8 N/V, measured pendulum frequency, pendulum and mass-step description |
| `scripts/rig/rig_inputs.m`, `scripts/rig/export_run.m` | MATLAB: the input of every rig run, and the CSV export after each run (§12.2) |
| `scripts/rig/characterise_rig.py` | Integrity, input reconstruction, angle sign, pendulum frequency and damping, break-away, cart model and closed-loop check of the rig recordings; Figure 28 (§12.5); `--calibrate`: the automatic calibration into metadata.txt (§12.5.5) |
| `data/rig/*.csv`, `RIG_GUIDE.md` | The 16 recordings of 6 Nov 2026 (raw, never edited); the guide holds the full record of that session (Appendix A) and of the later lab sessions |
| `data/rig_2026-*/`, `simulink/`, `scripts/rig/obs_step.m` and the other observer scripts, `experiments/analyze_*.py` | The closed-loop and balancing sessions of 26 Nov – 2 Dec 2026, the lab models and their analyses (RIG_GUIDE.md) |

**Diagrams**

| File | Contents |
|:---|:---|
| `figures/diagrams/*.svg` | Diagrams 1–14 as embedded in this README |
| `figures/diagrams/*.excalidraw` | The same diagrams as editable Excalidraw scenes |
| `figures/diagrams/src/*.json`, `render_diagrams.py` | Excalidraw element lists and the script that renders both formats from them |

### 14.3 Branch history

The project was developed on one branch per approach and then merged here, with full history, so
no commit or file was lost. The original branches still exist on GitHub unchanged:

| Branch | What it held |
|:---|:---|
| `main` | The testbed: plant, sensor model, classical baselines, metrics |
| `feature/approach-a-blackbox-lstm` | Approach A |
| `feature/approach-b-physics-informed` | Approach B (with A as its baseline) |
| `feature/approach-c-concurrent-learning` | Approach C (with A's engine) |
| `feature/approach-d-physics-icl` | Approach D (with A and B as baselines) |
| `feature/approach-e-hybrid` | Approach E (with B and D) |
| `feature/shared-benchmark` | All five side by side, and the rig-data tool |

The rig work of Nov–Dec 2026 was done on two short branches, `online-vs-frozen` and `rig-balancing`,
both merged here.

`git checkout <branch>` shows any of them exactly as it was. Each branch's diagrams are kept here
under a prefixed name (for example `approach_b_observer_block_diagram.svg`), and each branch's
README text is merged into the sections above.

---

## 15. References

Each entry was checked against the publisher record, IEEE Xplore, or the paper itself. DOIs are
given where confirmed.

1. H. T. Dinh, R. Kamalapurkar, S. Bhasin, and W. E. Dixon, "Dynamic neural network-based robust observers for uncertain nonlinear systems," *Neural Networks*, vol. 60, pp. 44–52, 2014.
2. E. J. Griffis, O. S. Patil, W. A. Makumi, and W. E. Dixon, "Deep recurrent neural network-based observer for uncertain nonlinear systems," *IFAC-PapersOnLine*, vol. 56, no. 2, pp. 6851–6856, 2023.
3. E. J. Griffis, O. S. Patil, Z. I. Bell, and W. E. Dixon, "Lyapunov-based long short-term memory (Lb-LSTM) neural network-based control," *IEEE Control Systems Letters*, vol. 7, pp. 2976–2981, 2023, doi:10.1109/LCSYS.2023.3291328.
4. E. J. Griffis, O. S. Patil, R. G. Hart, and W. E. Dixon, "Lyapunov-based long short-term memory (Lb-LSTM) neural network-based adaptive observer," *IEEE Control Systems Letters*, vol. 8, pp. 97–102, 2024, doi:10.1109/LCSYS.2023.3348706.
5. R. G. Hart, E. J. Griffis, O. S. Patil, and W. E. Dixon, "Lyapunov-based physics-informed long short-term memory (LSTM) neural network-based adaptive control," *IEEE Control Systems Letters*, vol. 8, pp. 13–18, 2024, doi:10.1109/LCSYS.2023.3347485.
6. B. Xian, D. M. Dawson, M. S. de Queiroz, and J. Chen, "A continuous asymptotic tracking control strategy for uncertain nonlinear systems," *IEEE Transactions on Automatic Control*, vol. 49, no. 7, pp. 1206–1211, 2004, doi:10.1109/TAC.2004.831148.
7. O. S. Patil, A. Isaly, B. Xian, and W. E. Dixon, "Exponential stability with RISE controllers," *IEEE Control Systems Letters*, vol. 6, pp. 1592–1597, 2022.
8. N. Fischer, R. Kamalapurkar, and W. E. Dixon, "LaSalle–Yoshizawa corollaries for nonsmooth systems," *IEEE Transactions on Automatic Control*, vol. 58, no. 9, pp. 2333–2338, 2013.
9. G. Chowdhary and E. Johnson, "Concurrent learning for convergence in adaptive control without persistency of excitation," in *Proc. 49th IEEE Conference on Decision and Control*, pp. 3674–3679, 2010.
10. G. Chowdhary and E. Johnson, "A singular value maximizing data recording algorithm for concurrent learning," in *Proc. American Control Conference*, pp. 3547–3552, 2011.
11. A. Parikh, R. Kamalapurkar, and W. E. Dixon, "Integral concurrent learning: Adaptive control with parameter convergence using finite excitation," *International Journal of Adaptive Control and Signal Processing*, vol. 33, no. 12, pp. 1775–1787, 2019, doi:10.1002/acs.2945.
12. H. K. Khalil, *High-Gain Observers in Nonlinear Feedback Control*, Advances in Design and Control. Philadelphia, PA: SIAM, 2017, ISBN 978-1-61197-485-0.
13. J.-B. Pomet and L. Praly, "Adaptive nonlinear regulation: Estimation from the Lyapunov equation," *IEEE Transactions on Automatic Control*, vol. 37, no. 6, pp. 729–740, 1992.
14. E. Lavretsky and K. A. Wise, *Robust and Adaptive Control with Aerospace Applications*. London: Springer, 2013.
15. B. E. Paden and S. S. Sastry, "A calculus for computing Filippov's differential inclusion with application to the variable structure control of robot manipulators," *IEEE Transactions on Circuits and Systems*, vol. 34, no. 1, pp. 73–82, 1987.
16. D. Shevitz and B. Paden, "Lyapunov stability theory of nonsmooth systems," *IEEE Transactions on Automatic Control*, vol. 39, no. 9, pp. 1910–1914, 1994.
17. S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
18. A. Savitzky and M. J. E. Golay, "Smoothing and differentiation of data by simplified least squares procedures," *Analytical Chemistry*, vol. 36, no. 8, pp. 1627–1639, 1964.
19. S. Van Huffel and J. Vandewalle, *The Total Least Squares Problem: Computational Aspects and Analysis*. Philadelphia, PA: SIAM, 1991.
20. J.-J. E. Slotine and W. Li, "On the adaptive control of robot manipulators," *International Journal of Robotics Research*, vol. 6, no. 3, pp. 49–59, 1987.
21. Feedback Instruments Ltd., *Digital Pendulum Control Experiments (33-936S)*, Crowborough, UK.
22. H. K. Khalil, *Nonlinear Systems*, 3rd ed. Upper Saddle River, NJ: Prentice Hall, 2002.
23. G. Chowdhary, T. Yucelen, M. Mühlegg, and E. Johnson, "Concurrent learning adaptive control of linear systems with exponentially convergent bounds," *International Journal of Adaptive Control and Signal Processing*, 2013.
24. R. Kamalapurkar, B. Reish, G. Chowdhary, and W. E. Dixon, "Concurrent learning for parameter estimation using dynamic state-derivative estimators," *IEEE Transactions on Automatic Control*, 2017.
25. G. Joshi, J. Virdi, and G. Chowdhary, "Asynchronous deep model reference adaptive control," in *Proc. Conference on Robot Learning (CoRL)*, 2020.
