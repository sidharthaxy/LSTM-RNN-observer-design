# Can an observer balance the pendulum starting untrained?

> **These are offline replays of rig recordings and closed-loop simulations. None of them are live runs.**
> - **Test 1** replays recordings made on the rig. The observers run in shadow and nothing is fed
>   back, so it shows how accurate each estimate would have been. It does not show whether the
>   pendulum would stay up.
> - **Test 2** and the sensitivity check simulate the vendor controller on a rigid-pendulum model
>   of the rig, with the observer in the angle D path. A model is not the rig. A case that balances
>   here could still fail live, and the reverse is possible too.

**Script:** `experiments/run_untrained_balance.py`. To reproduce:

```
python experiments/run_untrained_balance.py                       # all parts, about 25 min on 8 cores
python experiments/run_untrained_balance.py --part replay         # test 1, about 14 min
python experiments/run_untrained_balance.py --part closed-loop    # test 2, about 6 min
python experiments/run_untrained_balance.py --part sensitivity    # about 4 min
python experiments/run_untrained_balance.py --summary-only        # rebuild summary.txt from the CSVs
```

**Files in this folder:** `replay.csv` (test 1), `closed_loop.csv` (test 2), `sensitivity.csv`,
`summary.txt` (every summary table) and the `run_log_*.txt` console logs.

## Setup

- **Untrained models.** A–E each start from their untrained initial parameters, with an empty
  memory, their own online learning law, and the rig settings of `run_rig_evaluation.py`.
  - A, B and C start from a random initialization, run with seeds 0–4.
  - D and E start from their physics prior, so the seed changes nothing. Their five seeds give
    identical results, which makes each "5/5" for D or E a single case.
- **Two learning variants:**
  - **(a)** learning on from t = 0, through the hand lift;
  - **(b)** learning on only from the controller's switch-on (raw angle ≤ 0.2 rad), with the
    memory emptied at that moment.
- **Comparisons:**
  - **Trained frozen:** each model trained on `data/rig/run4_twotone_trial2`, as in
    `run_online_vs_frozen.py`, then not learning.
  - **E-phys:** the frozen E deployed on the rig (`obs_step.m`), in its rigid-pendulum form.
  - **Vendor:** the vendor controller's filtered derivative, du/dt → 1e4/(s² + 70.7 s + 1e4).
- **Test 1, replay (shadow):** run on `run13_vendor_asis`, `run14_balance_shadow`,
  `run15_balance_obs` and `run16_balance_obs`, with the command clipped to ±2.5 V.
  - Errors are measured against the zero-phase Savitzky–Golay reference, from switch-on + 3 s to
    the end of each run.
  - Each estimate is scored against the sample it is for (the "aligned" timing in
    `analysis_common.py`). The "as published" scores are also in the CSV.
- **Test 2, closed loop (simulation):**
  - The controller is the vendor's PendStabPD on the rigid-pendulum plant, with the plant gain at
    8 or 11 N/V.
  - Each run starts at run16's recorded catch. Before that, each observer is replayed through run16
    up to the catch, with learning set by its variant, so it arrives in the state it would have had
    on the rig.
  - The observer's angle rate then drives the D term (−1.8 × rate), either from the catch or
    switched in 10 s after it. Before the switch-in, the vendor's derivative drives the D term.
  - The observer always assumes 8 N/V.
  - A run counts as a failure if the angle passes 0.6 rad ("fell"), the cart reaches the 0.3 m
    safety stop, or the observer blows up ("diverged"). Otherwise it runs 60 s ("balanced").
- **Sensitivity (simulation):** the one untrained case that balanced (E, variant (b), switched in
  at +10 s, 8 N/V) and E-phys were also run switched in at +5, 10, 15, 20 and 30 s, with the plant at
  8, 9, 10 and 11 N/V.

## Results: model × test

Each cell shows the outcome and the count over seeds. In the closed-loop columns, "fell" covers
both the pendulum passing 0.6 rad and the cart reaching its safety stop; `closed_loop.csv` gives
the reason for each run.

| Model | Test 1 replay (4 runs × seeds) | From the catch, 8 N/V | Switched in at +10 s, 8 N/V | From the catch, 11 N/V | Switched in at +10 s, 11 N/V |
|:--|:--|:--|:--|:--|:--|
| A untrained (a) | no divergence | fell 5/5 | fell 5/5 | fell 5/5 | fell 5/5 |
| A untrained (b) | no divergence | fell 5/5 | fell 5/5 | fell 5/5 | fell 5/5 |
| B untrained (a) | no divergence | diverged 4/5, fell 1/5 | diverged 5/5 | diverged 5/5 | diverged 5/5 |
| B untrained (b) | no divergence | diverged 5/5 | diverged 5/5 | diverged 5/5 | diverged 5/5 |
| C untrained (a) | no divergence | fell 5/5 | fell 5/5 | fell 5/5 | fell 5/5 |
| C untrained (b) | no divergence | fell 5/5 | fell 5/5 | fell 5/5 | fell 5/5 |
| D untrained (a) | no divergence | fell | fell | fell | fell |
| D untrained (b) | no divergence | fell | fell | fell | fell |
| E untrained (a) | no divergence | fell | fell | fell | fell |
| E untrained (b) | no divergence | fell | **balanced** | fell | fell |
| A–E trained frozen | no divergence | fell (each) | fell (each) | fell (each) | fell (each) |
| E-phys trained frozen | no divergence | **balanced** | **balanced** | fell (cart stop at 1.68 s) | **balanced** |
| Vendor derivative | no divergence | **balanced** | **balanced** | **balanced** | **balanced** |

For D and E, a "fell" or "balanced" cell is one case, repeated identically over the five seeds.
The vendor rows have no observer: the vendor's derivative drives the loop throughout.

**Timing of the failures.**
- From the catch, every failing run ended 0.42–0.79 s after the catch. The exceptions were D
  trained frozen at 1.03 s and E-phys at 11 N/V at 1.68 s.
- Switched in at +10 s, they ended 0.65–1.57 s after the switch-in. The one exception was
  E (a) at 8 N/V, which lasted 7.7 s.
- In the last second before a failure, the observer's angle-rate error was 1.2–6 rad/s (B up to
  33 rad/s as it diverged). In the replays the same observers were off by 0.04–0.07 rad/s RMS
  (interquartile range). The loop went unstable, and the estimate's error grew with it.

### Test 1: replay, median over runs and seeds

| | A | B | C | D | E | E-phys |
|:--|--:|--:|--:|--:|--:|--:|
| Angle-rate RMSE, untrained (a) [mrad/s] | 65.3 | 67.7 | 40.3 | 70.6 | 47.6 | |
| Angle-rate RMSE, untrained (b) [mrad/s] | 65.1 | 67.4 | 38.5 | 64.4 | 51.9 | |
| Angle-rate RMSE, trained frozen [mrad/s] | 51.6 | 55.5 | 52.3 | 56.0 | 54.8 | 39.4 |
| Cart-velocity RMSE, untrained (a) / (b) [mm/s] | 20.2 / 20.3 | 17.0 / 16.9 | 12.6 / 12.5 | 15.6 / 17.6 | 15.2 / 15.4 | 10.9 (frozen) |
| Start-up peak error, untrained (a) / (b) [rad/s] | 1.67 / 1.68 | 1.69 / 1.68 | 1.18 / 1.63 | 1.71 / 1.74 | 2.50 / 4.07 | 0.83 (frozen) |
| Settled within 10 s, untrained (a) / (b) [share] | 0.25 / 0.25 | 0.25 / 0.25 | 0.80 / 0.60 | 0.25 / 0.25 | 0.50 / 0.50 | 1.00 (frozen) |
| Parameter drift from start, untrained (a) / (b) | 0.14 / 0.12 | 0.03 / 0.03 | 1.55 / 1.19 | 1.13 / 0.13 | 1.90 / 8.36 | 0 |
| Parameter bound reached, untrained (a) / (b) | no / no | no / no | no / no | yes / no | yes / yes | no |

- The vendor's filtered derivative scores 106 mrad/s for the angle rate and 10.3 mm/s for the cart.
- **No model diverged or produced a NaN** in any run, variant or seed.
- **Settling.** The angle-rate error, low-passed at 10 Hz, falls below 0.1 rad/s and stays there.
  Wherever the error is still above that level in the last second of the 10 s window, the run
  counts as not settled.
  - A, B and D (untrained and trained) settle only on run14. That run is quiet because of its
    ±0.5 V saturation.
  - E-phys settles on every run, in 1.6–2.5 s.
- **Memory rank gates** (median share of time open after learning starts):
  - C: 92–93%;
  - D and E (a): 45%, first open 4.75 s after learning starts;
  - D and E (b): never. Their memory never reaches the 60 windows the gate needs in the
    balancing data, which lacks excitation.
- **Hand lift.** Learning through the lift, variant (a), did no visible harm in the replay.
  - Untrained models: median peak error during the lift 0.37–0.40 rad/s.
  - Trained frozen: median 0.68 rad/s.

### Test 2: the balanced cases (last 30 s of 60)

| Case | Angle wobble std [mrad] | Cart std [mm] | Command chatter above 10 Hz [mV] | Peak command before the ±2.5 V clip [V] | Observer rate error RMS [mrad/s] |
|:--|--:|--:|--:|--:|--:|
| Vendor derivative, 8 N/V | 5.24 | 15.7 | 212 | 4.85 | — |
| Vendor derivative, 11 N/V | 3.59 | 9.93 | 220 | 4.85 | — |
| E-phys from the catch, 8 N/V | 2.97 | 9.83 | 18.7 | 2.57 | 17.8 |
| E-phys at +10 s, 8 N/V | 2.85 | 9.92 | 19.3 | 4.85 | 17.0 |
| E-phys at +10 s, 11 N/V | 6.01 | 2.21 | 20.2 | 4.85 | 60.3 |
| E untrained (b) at +10 s, 8 N/V | 4.33 | 12.1 | 15.0 | 10.3 | 13.9 |

The peak of 4.85 V is the vendor loop's catch transient, before the observer is switched in. E (b)'s
10.3 V peak (2.5 V reaches the plant) comes at its switch-in.

### Sensitivity: the E (b) success and E-phys, by switch-in time and plant gain

| Model, plant | +5 s | +10 s | +15 s | +20 s | +30 s |
|:--|:--|:--|:--|:--|:--|
| E untrained (b), 8 N/V | fell 0.9 s after | balanced | balanced | balanced | balanced |
| E untrained (b), 9 N/V | fell 0.8 s after | balanced | balanced | fell 1.4 s after | balanced |
| E untrained (b), 10 N/V | fell 0.6 s after | fell 1.0 s after | fell 1.2 s after | fell 1.0 s after | fell 1.1 s after |
| E untrained (b), 11 N/V | fell 0.8 s after | fell 1.0 s after | fell 1.4 s after | fell 1.1 s after | fell 1.0 s after |
| E-phys, 8–11 N/V | balanced | balanced | balanced | balanced | balanced |

## What each model did

- **A (black-box LSTM).** Stayed bounded in the replays, at 65 mrad/s against 52 when trained,
  and its parameters hardly moved. In the loop, every case went to the cart stop about 0.5 s after
  the catch, or about 1 s after the switch-in. Its random start has no model of the upright
  dynamics, so its rate estimate is likely wrong in the band the D term acts on. At 1.8 V per
  rad/s, an error of 1–2 rad/s is a few volts of wrong command.
- **B (physics-informed LSTM).** Bounded in shadow (67 mrad/s), but diverged in 39 of 40
  closed-loop cases, and its command ran to hundreds of volts before the clip. The likely cause:
  feeding its own estimate back to the plant moves the state outside anything it saw in the
  replay, and its estimate blows up there. It is the only model with a different failure mode.
- **C (concurrent-learning LSTM).** The most accurate untrained model in shadow: 38–40 mrad/s,
  better than any trained-frozen A–E (52–56), which were trained on hanging two-tone data. Its gate
  is open most of the time, because only the readout is gated. It still failed every closed-loop
  case, about 0.5 s after the catch. Shadow accuracy does not carry over to the loop: the vendor's
  derivative is 2.5× noisier, but its phase is right for the loop.
- **D (physics-structured integral CL).** The worst untrained shadow error (64–71 mrad/s). Its
  memory gate never opens in variant (b), because balancing data has too little excitation for 60
  well-conditioned windows. With the gate shut, D is left with its prior plus the instantaneous
  law, and it failed every closed-loop case.
- **E (hybrid).** In shadow, 48–52 mrad/s, with the largest parameter drift (8.4 in variant
  (b)), hitting the projection bound. Variant (a), which learns through the lift, failed
  everywhere in the loop. Variant (b) failed from the catch, but balanced when it had learned for
  at least 10 s under the vendor's loop before being switched in, and only with the plant at the
  8–9 N/V it assumes. Even then it failed once (9 N/V, +20 s). At 10–11 N/V, or switched in at
  +5 s, it failed every time.
- **E-phys (trained, frozen, rigid-pendulum form).** The only observer that balanced reliably:
  20 of 20 switched-in cases at 8–11 N/V, and from the catch at 8 N/V. It failed only from the
  catch at 11 N/V (cart stop at 1.68 s). The as-learned trained E fails everywhere, like trained
  A–D. That matches the earlier balance simulations: what makes E-phys work is the correct upright
  coupling in its rigid-pendulum form, not training as such.

## Verdict

**No. No observer could balance the pendulum starting with no prior training.**
- Put in the angle D path from the catch, every untrained model failed within 0.8 s: 0 of 100
  cases balanced.
- The only untrained successes were E, variant (b). It learned online for 10 s or more while the
  vendor's derivative balanced the pendulum, and was switched in only after that, with the plant
  at the gain it assumes.
  - That is short online training under a working controller, not balancing from scratch.
  - It was fragile: it failed with 1–2 N/V of gain error, when switched in at +5 s, and in one
    case at 9 N/V.
- In the replays, every untrained model stayed bounded, and C and E were about as accurate as
  their trained counterparts. Accurate shadow estimates still did not give a stable loop.
- The models trained on hanging data fail in the loop too, frozen or not. Only E-phys, with the
  physical upright coupling, balanced reliably.

## Caveats

- **Simulations, not the rig.** The closed-loop plant is the rigid-pendulum model used in
  `analyze_balance_obs_run16.py`. It has no friction, no backlash and no encoder quantization in
  the loop, and the motor gain is a constant (8 or 11 N/V).
- **One initial condition.** Every closed-loop run starts from run16's recorded catch.
- **Seeds.** D and E are seed-independent, so the five seeds count as one case. The seed spread
  applies to A, B and C only.
- **Replay limits.** Test 1 shows estimate accuracy only. The recorded commands came from the
  vendor's derivative or the rig's frozen E, never from the observer being replayed.
- **Settling** is judged on a 10 s window. "Not settled" means the error was still above 0.1 rad/s
  in the last second of that window.
