# Online vs frozen learning, observers A–E, on recorded rig data

> **These are offline replays of recordings made on the rig, not live runs.**
> - The observers are causal, so a replay shows what each would have estimated live.
> - Nothing was fed back to the rig: in the recordings, the controller used the vendor's or the dirty
>   derivative.
> - In a live loop, online learning would also change the estimates the controller acts on, so the
>   closed-loop effect of a drifting model could be worse than shown here.

**Script:** `experiments/run_online_vs_frozen.py`. To reproduce:

```
python experiments/run_online_vs_frozen.py          # about 5 min on 8 cores
python experiments/run_online_vs_frozen.py --plot-only
```

## Setup

- **Training.** Each model learns online on `data/rig/run4_twotone_trial2` (the recording the lab's
  frozen E came from), with the rig settings of `run_rig_evaluation.py`, seed 0. Its final parameters
  are its "trained parameters".
- **E-phys.** The frozen E deployed on the rig (`obs_step.m`) is E's trained vector in the
  rigid-pendulum form. It is replayed here identically to `obs_step.m`, and runs as a sixth variant,
  because it is the one that showed the 2° angle offset.
- **Test runs:**
  - `run13_vendor_asis` (vendor balancing, 30 s);
  - with more excitation: `run10_damp_k02/k04_dirty/obs_v2` and `run11_largeswing_trial2` (1 Dec).
  - The command is clipped to ±2.5 V.
- **Modes:**
  - **frozen:** no learning.
  - **online:** frozen until the learning start, then the model's own law: A gradient,
    B physics-informed, C concurrent learning, D integral CL, E blended. The memory of C, D and E is
    emptied at the start, so the hand lift is never learned.
  - **Learning start:** on the vendor run, when the controller enables (3.932 s); on the swing runs,
    at the release.
  - Two sensitivity variants: **online +3 s** (learning starts 3 s later, once the observer has
    recovered from the hand lift), and **online, memory kept** (C, D, E keep the windows recorded in
    training).
- **Reference:** Savitzky–Golay velocities (cubic, 0.301 s, zero phase). The vendor controller's
  filtered derivative is scored against the same reference for comparison.
  - The observers' `update()` returns the estimate for the next sample; it is scored against that
    sample (see the caveats).

## Table: vendor balancing, 6–29.8 s

- **Units:** angle rate in mrad/s, cart velocity in mm/s, angle offset in mrad (the mean of estimate
  minus measured, in the logged sign).
- **"div. t":** blew up t seconds after the controller enabled.
- **Drift:** ‖θ − θ₀‖/‖θ₀‖ at the end.
- **Bound:** the largest ratio to the parameter projection's limit; 1.00 means it reached the limit.

| Model | Angle rate: frozen | online | online +3 s | memory kept | Cart velocity: frozen | online | Angle offset: frozen → online | Drift / bound, online | Memory rank gate (online) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 40.3 | **887** | 89 | – | 15.3 | 46.3 | 120 → 3 | 1.76 / **1.00 (hit)**, oscillates | no memory | **drifts** |
| B | 42.8 | 65.6 | 49.1 | – | 11.7 | 12.3 | −2.9 → 0.0 | 0.02 / 0.48 | no memory | **drifts** (worse) |
| C | 41.0 | 41.3 | 99.2 | **35.9** | 14.8 | 14.2 | 276 → 2 | 0.69 / 0.35 | never full rank (11 of 16) | **no change**; helps with memory kept |
| D | 44.0 | 55.3 | 49.6 | 154.5 | 16.8 | 16.8 | 3.6 → −0.1 | 0.06 / 0.03 | never opens (300 windows, λ_min ≈ 0) | **drifts** (worse) |
| E | 44.2 | **div. 0.9 s** | div. 6.9 s | 54.2 | 11.1 | div. | 1.0 → 4.7 (memory kept) | blew up / 0.80 | never reached 60 windows | **diverges**; worse with memory kept |
| E-phys | 43.1 | **div. 1.2 s** | div. 5.6 s | 54.0 | 12.4 | div. | **−32.6 → +4.6** (memory kept) | blew up / 0.70 | never reached 60 windows | **diverges**; worse with memory kept |
| *Vendor filtered derivative* | *119.7* | | | | *11.9* | | | | | |

**The 1 Dec swing runs** (4 damping runs plus the large swing; angle rate from 1 s after the release):

| Model | Frozen, damping runs (median) | Frozen, large swing | Online / frozen, median (range) | Blew up | Memory kept: online / frozen | Verdict |
|---|---|---|---|---|---|---|
| A | 38.7 | 836 | 1.29 (1.19–2.37) | 0 of 5 | – | drifts |
| B | 40.0 | 731 | 1.21 (1.15–1.27) | **1 of 5** (large swing, 0.9 s after release) | – | drifts |
| C | 35.4 | 799 | **0.88 (0.53–0.91)** | 0 of 5 | 1.23 (0.33–1.32) | **helps** |
| D | 57.9 | 481 | 1.12 (0.84–1.81) | 0 of 5 | 2.30 (1.78–3.31) | drifts / mixed |
| E | 34.5 | 38.6 | – | **5 of 5** | 1.02 (0.99–1.09) | diverges; nothing with memory kept |
| E-phys | 34.5 | **31.1** | – | **5 of 5** | 1.02 (0.99–1.36) | diverges; nothing with memory kept |
| *Vendor filtered derivative* | *41.5–54.7* | *117* | | | | |

The ranking holds with more excitation. C is the only model that gains from online learning; E
blows up whenever its memory starts empty.

## Findings

- **Frozen, the models are equal near upright** (40–44 mrad/s), and all are about 3× better than the
  vendor's filtered derivative.
  - With tiny, quantised motion, the observer's filter does the work, not the model.
  - One difference: E-phys, the deployed form, is the only one with real high-frequency noise there
    (25 mrad/s above 10 Hz, against about 4 for the others). Its rigid-pendulum coupling is large at
    upright, where E as learned has it near zero. That is still 4× less than the vendor's derivative
    (104 above 10 Hz).
  - The model matters on the large swing: only E and E-phys stay accurate (31–39 mrad/s), while A–D
    give 480–840.
- **Drift and bounds:**
  - **A** reaches its weight bound on the balancing run, with its parameters oscillating by about 5%
    of their norm each second, then jumping.
  - **B** stays well inside its bounds but gets 20–50% worse. On the large swing it hits its bounds
    and goes NaN.
  - **D** moves little but in the wrong direction: its coupling ml changes sign on the balancing run.
- **E's blow-up:**
  - Within 1–7 s of the start, its cart mass estimate runs away from 2.6 kg (to anywhere between 1.6
    and 23 kg at the moment it blows up), and its gravity term mgl collapses from 1.02 to about 0.
  - This happens in every run, and with the late start too. The cause is not the hand lift.
  - With its memory empty, E's blended law puts all of its fast instantaneous adaptation on every
    parameter direction.
  - With the training memory kept, E is stable (drift 0.1–0.4) but gains nothing.
  - A check on a 6 Nov two-tone recording confirms it: the trained E continued without a pause is
    stable, but frozen for 2 s and restarted with an empty memory, it blows up.
- **The memory rank gates:**
  - **C:** its stack reaches full rank about 2.5 s after the start on every swing run (93–95% of the
    time), but never on the balancing run (rank 11 of 16).
  - **D:** its gate never opens on the balancing or damping runs (λ_min ≈ 0: the cart barely moves),
    and opens on the large swing only after 19.6 s (65% of the time).
  - **E:** its memory never reached the 60 windows needed before it blew up.
- **NaN:** E and E-phys in every online run with an emptied memory; B on the large swing. No frozen run
  produced a NaN.

### E's 2° angle offset

- **Online learning removes it:** E-phys goes from −32.6 mrad to +4.6 mrad with the memory kept
  (−6.6 mrad just before the blow-up in the +3 s run).
- **The cost:** the angle-rate estimate, the only E output the balancing controller would use, gets
  25% worse (43 → 54 mrad/s). With the memory emptied, E blows up instead.
- **It is not worth fixing this way:**
  - the offset never reached the rate estimate;
  - E as learned has no offset at all (1.0 mrad). The offset comes from converting the parameters
    to the rigid-pendulum form, through the constant cart force f0.
  - With the memory kept, E-phys ends practically identical to E (54.0 vs 54.2 mrad/s): the training
    memory pulls it back to the parameters as learned.

## Verdict per model

| Model | Online learning on this rig data |
|---|---|
| A | **Drifts.** Hits its weight bound and oscillates on balancing; 1.2–2.4× worse on swings. |
| B | **Drifts.** 1.2–1.5× worse everywhere; NaN on the large swing. |
| C | **Helps a little where there is excitation** (swings: median −12%, up to −47%). Does nothing on balancing, where its memory never reaches full rank. With the training memory kept, it helps on balancing (−12%) but hurts on swings. |
| D | **Drifts / no benefit.** 26% worse on balancing, mixed on swings, 1.8× worse on the large swing; its rank gate stays shut. |
| E, E-phys | **Diverges** whenever its memory starts empty (all 6 runs, even with a late start). With the training memory kept it is stable and does nothing (±2%), or is 23% worse on balancing. |

**For the rig, keep E frozen.** No online variant beat frozen E or E-phys on any run.

## Caveats

- **One training recording, one seed (0).** A and C depend on their random initialisation.
- **The reference has its own error:** about 2 mrad/s on swings, and more on the balancing run, where
  the angle moves only ±4 encoder counts.
- **Timing alignment, a pre-existing issue in the rig evaluation.** `update()` returns the estimate
  for the next sample. `run_rig_evaluation.py` scores it against the current sample, a 1 ms lead.
  - That adds about acceleration × 1 ms to its velocity errors: on the large swing, 41.6 instead of
    31.1 mrad/s for E-phys.
  - Here the estimates are aligned. The earlier rig numbers produced with that script are slightly
    pessimistic on fast swings.

## Files

| File | Contents |
|---|---|
| `vendor_table.csv` | Every mode, both windows (6–29.8 s, 20–29.8 s), drift, bounds, gate, verdicts |
| `swing_table.csv` | The same, per swing run |
| `all_rows.csv` | Every replay, every metric |
| `memory_and_parameters.csv` | Rank gates, and the physical parameters of D, E and E-phys at the start and end |
| `drift_traces.csv` | Parameter drift and bound ratio every 20 ms |
| `trained_parameters.csv` | Parameters after training |
| `online_vs_frozen.png` | The figure |
| `run_log.txt` | Full printout |
