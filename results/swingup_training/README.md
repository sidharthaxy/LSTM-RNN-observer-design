# Does training on swing-up data let the observers learn a model good enough to balance?

> **These are offline replays of rig recordings and closed-loop simulations. None of them are live runs.**
> - **Training** replays each recording through the observers, learning as they would have in shadow
>   on the rig. Nothing was fed back: in every recording the vendor's controller ran alone.
> - **Balancing and tap recovery** are simulated: the vendor's PendStabPD controller on a
>   rigid-pendulum model of the rig, with the observer in the angle D path. A model is not the rig.

**Script:** `experiments/run_swingup_training.py`. To reproduce:

```
python experiments/run_swingup_training.py                 # about 36 min on 8 cores
python experiments/run_swingup_training.py --summary-only  # rebuild summary.txt from the CSVs
```

**Files in this folder:**
- `quality.csv` (the recordings);
- `training.csv` (one row per model, recording and seed);
- `heldout.csv`;
- `closed_loop.csv`;
- `taps_shadow.csv`, `taps_closed_loop.csv`;
- `summary.txt` (every summary table), `run_log.txt`.

## The recordings (`data/rig_2026-12-03`, 3 Dec)

All five come from `simulink/swingrec.mdl`, the vendor's SwingHoldPendulumExtra with logging added.
Each starts hanging still, and the controller swings the pendulum up by itself.

| Recording | Catch | Side | Outcome |
|:--|--:|:--|:--|
| run17_swingup_trial1 | 27.391 s | 2π | held to the end (32.6 s) |
| run17_swingup_trial2 | 24.902 s | 0 | held to the end (35.1 s) |
| run17_swingup_trial3 | 24.706 s | 0 | held to the end (35.3 s) |
| run17_swingup_fail1 | 24.453 s | 0 | failed catch: left the zone after 0.25 s; the 0.4 m safety stop ended the run at 25.0 s |
| run18_swingup_nudge | 25.590 s | 2π | held to the end, through two finger taps |

**Data quality:**
- 1 kHz with no gaps or NaN. The angle is on the encoder grid, continuous and unwrapped, and the
  cart stays within ±0.2 m (fail1: −0.40 m).
- The command is logged before the DAC's ±2.5 V clip. Every run exceeds it at the catch, with 3–6 V
  for up to 0.27 s.
- The first swing beyond 90° from hanging comes at 9.9–10.5 s.

**The zone flag is not in the files.** `export_run(..., [1 2 3])` writes only the first three simout
columns. The catch is therefore taken as the first sample within 0.2 rad of upright. The hold law,
fitted from that sample on, then reproduces the logged command to better than 0.001 mV in all five
runs. Its gains are exactly those in the model's masks:

u = −25 θ − 0.2 ∫θ − 1.5 θ̇_f + 7 x + 0.5 ∫x + 4 ẋ_f

These differ from PendStabPD's −25, −0.1, −1.8, +8, +0.3, +4.

**fail1, a failed catch, not a miss.**
- The swing before came within 0.35 rad of upright (23.28 s).
- The next swing entered the zone at 24.453 s, moving at only 0.24 rad/s. The hold commanded −5.2 V
  (clipped to −2.5 V) and pushed the pendulum through upright and out of the zone on the other side
  in 0.25 s.
- The swing-up resumed, and the 0.4 m stop ended the run.

**run18, the taps.** The onsets are found from the angle rate.

| Tap | Onset | Rate step | Peak angle | Cart reached | Back within 15 mrad |
|:--|--:|--:|--:|--:|--:|
| 1 | 32.51 s | −0.52 rad/s | 74 mrad | 0.10 m | about 3 s |
| 2 | 46.23 s | +1.56 rad/s | 172 mrad | 0.18 m | about 3 s |

## Setup

- **Training** works as a live shadow run. Each model starts from its untrained initial
  parameters, with an empty memory and its own online law, using the rig settings of
  `run_rig_evaluation.py`. The command is clipped to ±2.5 V, and learning is on from t = 0 over the
  whole recording.
  - On run18, learning is paused from 1 s before to 1 s after each tap (31.51–33.51 s and
    45.23–47.23 s). The observers' data buffers restart when it resumes, so no memory window spans
    a tap.
  - Comparison: the same models trained on `data/rig/run4_twotone_trial2` (hanging only).
  - A, B and C run seeds 0–4. D and E start from their physics prior, so the seed changes nothing
    (seed 0).
- **D-phys and E-phys** are the trained D and E converted to the rigid-pendulum form, as for the rig's
  frozen E: m11 and m22 constant, m12 = ml cos θ, gravity mgl cos θ, with values taken at hanging.
- **Held-out prediction:** the four 6 Nov held-out runs, as in README §12, scored by one-step
  acceleration and 0.5 s prediction NMSE.
- **Closed loop (simulation):** set up as in `results/untrained_balance`.
  - The controller is PendStabPD (not swingrec's hold gains) on the rigid-pendulum plant, at 8 or
    11 N/V, starting from run16's recorded catch.
  - Each frozen model is first replayed through run16 up to the catch. It then drives the angle D
    term from the catch, or switched in 10 s after it.
  - Every case also runs **mirrored**: (x, θ, u) → (−x, 2π − θ, −u), a symmetry of the plant.
    run16 is caught on one side of upright and the swing-ups on both, and A and C take the angle
    itself as input. Mirroring changed the outcome only in a few of C's seeds and in E trained on
    fail1 at 11 N/V, so the two sides are counted together below.
  - **Outcomes:**
    - **"quiet":** balanced 60 s with an angle wobble at most 15 mrad std over the last 30 s (the
      vendor's derivative gives 5.2);
    - **"oscillating":** stayed up, but in a sustained swing of more than 15 mrad std;
    - **"fell":** the angle passed 0.6 rad, or the cart reached the simulation's 0.3 m stop.
- **Taps (simulation):** 8 N/V, observer switched in at +10 s. The angle rate is stepped by run18's
  two taps (−0.52 and +1.56 rad/s) at +20 s and +34 s.

## Results

### Balancing: model × training data (simulation)

Each cell shows the outcome, with counts over seeds and both mirror sides.
- **"Swing-up"** pools trials 1–3 and run18 (with the taps excluded from learning).
- **fail1** is listed separately.
- B diverged while training on every swing-up recording, so it has no swing-up model to test.

| Model | Trained on | From the catch, 8 N/V | Switched in at +10 s, 8 N/V | From the catch, 11 N/V | Switched in at +10 s, 11 N/V |
|:--|:--|:--|:--|:--|:--|
| A | two-tone | fell 10/10 | fell 10/10 | fell 10/10 | fell 10/10 |
| A | swing-up | fell 40/40 | fell 40/40 | fell 40/40 | fell 40/40 |
| B | two-tone | fell 10/10 | fell 10/10 | fell 10/10 | fell 10/10 |
| B | swing-up | diverged in training | diverged in training | diverged in training | diverged in training |
| C | two-tone | fell 10/10 | fell 10/10 | fell 10/10 | fell 10/10 |
| C | swing-up | oscillating 2/40, fell 38/40 | oscillating 3/40, fell 37/40 | fell 40/40 | fell 40/40 |
| C | fail1 | oscillating 1/10, fell 9/10 | quiet 2/10, oscillating 1/10, fell 7/10 | fell 10/10 | fell 10/10 |
| D | two-tone | fell | fell | fell | fell |
| D | swing-up | fell 8/8 | fell 8/8 | fell 8/8 | fell 8/8 |
| D-phys | two-tone | fell | fell | fell | fell |
| D-phys | swing-up | fell 8/8 | fell 8/8 | fell 8/8 | fell 8/8 |
| **E** | two-tone | fell | fell | fell | fell |
| **E** | **swing-up** | oscillating 8/8 | **quiet 8/8** | fell 8/8 | **quiet 8/8** |
| E | fail1 | oscillating | oscillating | oscillating 1/2, fell 1/2 | oscillating 1/2, fell 1/2 |
| E-phys | two-tone | **quiet** | **quiet** | fell | **quiet** |
| E-phys | swing-up | oscillating 8/8 | **quiet 8/8** | fell 8/8 | **quiet 8/8** |
| E-phys | fail1 | oscillating | oscillating | oscillating | oscillating |

D and D-phys trained on fail1 fell in every case, as did A on fail1.

**The quiet cases:**

| Case | Wobble [mrad] | Cart std [mm] | Observer rate error RMS [mrad/s] | Command chatter above 10 Hz [mV] |
|:--|--:|--:|--:|--:|
| E (swing-up), +10 s, 8 N/V | 5.0–6.7 | 13–18 | 18–30 | 16–19 |
| E (swing-up), +10 s, 11 N/V | 2.8–3.6 | 6.5–10 | 14–26 | 15–25 |
| E-phys (two-tone), +10 s, 8 N/V | 2.6–3.0 | 7.5–9.5 | 13–18 | 19–23 |
| Vendor derivative, 8 N/V (untrained-balance study) | 5.2 | 15.7 | — | 212 |

**From the catch**, the swing-up-trained E and E-phys stay up at 8 N/V, but in a sustained swing of
0.10–0.15 rad std, with commands of 5 V before the clip. At 11 N/V they fall. E-phys trained on
two-tone data is quiet from the catch at 8 N/V and also falls at 11 N/V. The swing-up models agree
with the simulated plant on the pendulum (ml, J and mgl within 6–10%), but put the cart mass at
3.2–3.4 against the plant's 2.34. That mismatch is the likely reason the catch transient settles
into a swing rather than dying out. This was not diagnosed further.

### Training

| | A | B | C | D | E |
|:--|:--|:--|:--|:--|:--|
| Bounded on swing-up data | yes (25/25) | **no: diverged at 5.4–5.9 s in every run and seed**, as the swing first reaches about 1 rad from hanging | yes (25/25) | yes | yes |
| Drift from start, swing-up / two-tone | 2.3 / 0.45 | — / 0.10 | 3.5 / 0.72 | 2.0–2.5 / 1.36 | 1.7–2.2 / 1.44 |
| Bound ratio at end, swing-up | 1.00 (on the bound) | 1.00 | 0.72–1.00 | 0.87–1.00 | 0.83–1.00 |
| Memory gate, swing-up | — | — | open 90–96% of the time, from 2.6 s | **opens: 76–91% of the time, first at 5.6–6.4 s** | same windows as D; 8–9 of 10 directions identified |
| Memory gate, two-tone | — | — | open 95% | **never opens** | never opens; 7 of 10 identified |
| Angle-rate error during the swing-up, while learning [rad/s] | 2.8–3.0 | (diverged) | 0.27–0.29 | 1.3–1.4 | 1.3–1.4 |
| Same, frozen after training (in-sample) [rad/s] | 1.9–2.7 | — | 0.29–1.0 | 0.57–1.95 | **0.058–0.089** (fail1: 0.34) |
| Angle-rate error in the hold, frozen after training (trials 1–3) [mrad/s] | 154–349 | — | 45–51 | 41–46 | **35–38** |

While it learns, E's estimate is poor through the swing-up (1.3 rad/s) because its parameters are
still moving. Frozen at the end, the same model tracks the whole swing to 0.06–0.09 rad/s, with no
lag and unit gain.

### D and E: does the swing-up pin down the upright coupling?

The coupling is m12(θ) = c0 + c1 cos θ + c2 sin θ. Values shown are E's (D's in brackets).

| | Two-tone | Swing-up trials 1–3, run18 | fail1 |
|:--|--:|--:|--:|
| c0 (constant) | −0.051 (−0.012) | 0.001 (0.002–0.003) | 0.012 (0.006) |
| c1 (cos θ) | 0.054 (0.013) | 0.155–0.163 (0.110–0.126) | 0.099 (0.140) |
| c2 (sin θ) | −0.000 (−0.024) | 0.000–0.001 (−0.000–0.002) | −0.000 (0.011) |
| m12 at upright, as learned | **0.003** (0.001) | **0.156–0.164** (0.113–0.129) | 0.110 (0.146) |
| m12 at hanging, as learned | −0.106 (−0.025) | −0.154 to −0.162 (−0.107 to −0.123) | −0.087 (−0.134) |
| ml from gravity, mgl / g | 0.104 (0.271) | 0.151–0.158 (**0.001–0.317**) | 0.091 (0.316) |
| Memory information along m12 at upright | 0.0005 | 116–131 | 358 |
| E's weight on its memory along that direction | 0.04 | 0.9999 | 1.0 |
| Spread of cos θ in the training data (std) | 0.005 | 0.76–0.77 | 0.63 |

- **Two-tone (hanging only).** cos θ stays within 0.5% of −1, so the constant and the cos term
  cannot be told apart. Only their difference, m12 at hanging, is learned. m12 at upright is left
  near 0, which is why the as-learned models fell and the rigid-form conversion was needed.
- **Swing-up.** cos θ covers the whole circle, so the memory pins the upright direction 10⁵ times
  more strongly.
  - E learns c0 ≈ 0 and c1 ≈ ml **by itself**: m12 at upright = −(m12 at hanging) within 1.5%, and
    ml agrees with mgl / g within 3%. That is exactly the rigid form, and converting it changes
    nothing (E and E-phys behave the same in every test).
  - D also gets the coupling right, but its gravity term is inconsistent with it: mgl / g = 0.32 on
    trial 1 and run18, and 0.001 on trials 2 and 3. Its rigid form keeps that wrong gravity, which is
    why D-phys fails too.

### Held-out prediction (the four 6 Nov runs, median over runs and seeds)

| Model | 0.5 s θ NMSE, two-tone | 0.5 s θ NMSE, swing-up (trials 1–3, run18) | One-step θ̈ NMSE, two-tone | One-step θ̈ NMSE, swing-up |
|:--|--:|--:|--:|--:|
| A | 0.51 | 6.6–19 | 0.48 | 79–146 |
| B | 0.53 | (diverged) | 0.57 | (diverged) |
| C | 0.26 | 30–86 | 0.32 | 22–72 |
| D | 0.31 | 0.24–1.5 | 0.38 | 0.26–1.12 |
| **E** | **0.0081** | **0.0052–0.011** | **0.133** | **0.114–0.188** |
| E-phys | 0.0083 | 0.0058–0.0083 | 0.134 | 0.117–0.185 |

- E trained on the swing-up predicts the hanging held-out runs **as well as E trained on hanging
  data**. Learning the upright cost it nothing near hanging.
- The black boxes A and C get 10–300× worse: the swing-up uses up their capacity far from the
  held-out data.
- E trained on fail1 (25 s, ending at the stop) is much worse (0.48).

### Taps

**In shadow** (frozen models replayed on run18), angle-rate error in the 3 s after each tap [mrad/s]:

| | Quiet hold | Tap 1 RMS / peak | Tap 2 RMS / peak |
|:--|--:|--:|--:|
| Vendor's filtered derivative | 112 | 90 / 268 | 120 / 518 |
| E (swing-up, trials 1–3) | 39–44 | 48–52 / 283–312 | 159–176 / 824–893 |
| E (two-tone) | 41 | 208 / 890 | 616 / 2142 |
| E-phys (two-tone) | 41 | 69 / 398 | 235 / 1083 |
| D (swing-up) | 35 | 161–174 / 606–706 | 479–518 / 1410–1654 |
| A, C (swing-up) | 36–330 | 201–1405 / 745–4745 | 625–3331 / 2156–9171 |

The swing-up-trained E is the best observer through the taps. It is still slower than the vendor's
derivative on the large tap: a step it cannot predict reaches its estimate only through the angle
measurement.

**In closed loop** (simulation, 8 N/V, observer switched in at +10 s):

| | Recovered from both taps | Peak angle / cart after tap 2 |
|:--|:--|:--|
| Vendor derivative | yes | 191 mrad / 0.19 m (back within 15 mrad in 2.7 s) |
| E-phys (two-tone) | yes (2/2) | 317 mrad / 0.28 m (2.2 s) |
| E (swing-up): trial 1 and run18 | yes (4/4) | 347–358 mrad / 0.26–0.28 m (not back within 15 mrad within 10 s) |
| E (swing-up): trials 2 and 3 | no (0/4): cart at the 0.3 m stop 0.3–0.4 s after tap 2 | — |
| E (fail1) | 1/2 | — |
| A, B, C, D, D-phys | none | — |

- Every E variant that was still balancing survives tap 1. E trained on two-tone data falls at the
  switch-in, before the taps.
- On tap 2, E swings about 1.8× further than the vendor's loop and takes the cart to within a few
  centimetres of the simulation's 0.3 m stop. Whether it survives depends on those centimetres.
  - The rig's swingrec stops at 0.4 m. PendStabPD, the simulated controller, stops at 0.3 m.
  - On the rig, the vendor's loop took the cart to 0.18 m.

## What each model did

- **A (black-box LSTM).** Bounded, but it ends on its parameter bound and never learns the swing (2–3
  rad/s error even frozen). Its held-out prediction gets 13–300× worse. It never balanced, whatever
  it was trained on. **Swing-up training does not help A.**
- **B (physics-informed LSTM).** Diverges on every swing-up recording and seed at 5.4–5.9 s, as the
  swing first reaches about 1 rad from hanging. It cannot be trained on swing-up data at all.
  Trained on two-tone, it falls.
- **C (concurrent-learning LSTM).** Bounded, and its memory gate opens, but frozen it still misses
  the swing (0.3–1 rad/s). Of 200 cases trained on swing-up recordings, it balanced quietly in only
  2, both trained on fail1, and 7 others stayed up while oscillating. Its held-out prediction gets
  70–300× worse. **Not usable.**
- **D (physics-structured integral CL).** Swing-up data opens D's memory gate, which never opens on
  hanging data, and D learns the upright coupling. But its gravity term comes out inconsistent (from
  near zero to 3× too large, depending on the trial), and it fell in every closed-loop case. The
  rigid form inherits the wrong gravity, so it fell too. **Swing-up training is necessary for D, but
  not sufficient.**
- **E (hybrid).** Swing-up data identifies the upright coupling, giving the rigid form without the
  conversion. It is identical across trials 1–3 and run18 to within 5%.
  - Frozen, it tracks the swing to 0.06–0.09 rad/s (trials 1–3 and run18) and predicts the
    held-out runs as well as when trained on hanging data.
  - Switched in at +10 s, it balances quietly at both 8 and 11 N/V (8/8 each).
  - From the catch, it stays up at 8 N/V only in a sustained swing, and falls at 11 N/V.
  - It recovers from tap 1 everywhere, and from tap 2 in half the cases.
  - Trained on the short failed run (fail1), it is noticeably worse everywhere.
  - **Swing-up training fixes E's upright model by itself.**
- **E-phys (two-tone)**, the deployed frozen observer, for reference: still the most robust in the
  closed-loop tests. It is quiet from the catch at 8 N/V, and it survives both taps.

## Verdict

**For E, yes. For A–D, no.**
- Trained on a vendor swing-up, E learns the upright coupling from the data, with no rigid-form
  conversion. As learned, it balances quietly in simulation when switched in after the catch, at
  both motor gains. It is as good as the converted hanging-data model there, and it keeps its
  prediction accuracy near hanging.
- It does not beat the deployed E-phys:
  - from the catch, it settles into a sustained swing (8 N/V) or falls (11 N/V);
  - it handles the large tap worse.
- D learns the coupling but not a consistent gravity term. A and C cannot learn the swing. B
  diverges on it.

## Caveats

- **Simulations and replays, not the rig.**
  - The plant is E's model of run5 (hanging data) in rigid form. It has no backlash and no
    quantization beyond the encoder grid, and its motor gain is a constant (8 or 11 N/V).
  - The closed loop uses PendStabPD's gains and its 0.3 m stop, not swingrec's hold gains and 0.4 m
    stop.
  - Every closed-loop run starts from run16's recorded catch.
- **The swing-up models disagree with the simulated plant on the cart mass** (3.2–3.4 against
  2.34). Which is closer to the rig is not known from these data. The manual gives 2.63.
- **D and E are seed-independent.** Each of their "8/8" counts is four recordings × two mirror sides.
- **The catch time is inferred**, because the zone flag was not exported. The exact fit of the hold
  law from that sample confirms it.
- **The taps:** run18's onsets come from the angle rate (32.51 s and 46.23 s; the notes said about
  31 s and 47 s). The simulated taps are instant steps of the angle rate of the same size. They are
  not finger forces.
