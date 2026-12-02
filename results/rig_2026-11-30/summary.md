# Lab sessions 30 Nov and 1 Dec 2026: the frozen E observer in the closed loop

**Data:**
- `data/rig_2026-11-30/` (11 runs);
- `data/rig_2026-12-01/` (the clean repeats of 1 Dec and the flag test, 6 runs).

**Scripts:**
- `experiments/analyze_rig_2026_11_30.py`, with results in this folder;
- `experiments/analyze_rig_2026_12_01.py`, with results in `results/rig_2026-12-01/`.

Each folder has CSVs of every table and a `run_log.txt`.

**Which runs count.**
- **Damping and large swing:** the 1 Dec repeats. They started with the pendulum hanging still.
- **Centring loop:** the 30 Nov two-tone runs, which were clean.
- **Superseded:** the 30 Nov swing runs (section 0) are kept for reference only.

## 0. The 30 Nov swing runs: an angle-zero problem

- **What happened:** the vendor encoder block reads π at the moment the model starts, wherever the
  pendulum is. The 30 Nov swing runs (run9, run10, run11) were started while the pendulum was
  already swinging, at 40–280 °/s at t = 0. So in those runs, π is not the hanging position.
- **Where the pendulum actually hung, in logged deviation from π:**
  - run9: dirty +18.3°, obs +3.9°;
  - run10 k01: dirty +8.6°, obs −1.6°;
  - run10 k02: dirty +8.2°, obs +8.7°;
  - run10 k04: dirty −18.8°, obs −20.6°;
  - run11: −45.0°.
- **The consequence:** the observer was fed a wrong gravity direction, and the release amplitudes
  noted in the lab were logged peaks, not real ones.
- **The fix:** the 1 Dec repeats started still. Their zero is correct to within 0.4°.
- **What the repeats changed:**
  - the 30 Nov finding "observer 25–30% slower at K 0.4" did not hold up (section 4);
  - the large-swing result now stands on a live recording instead of an offline correction.

## 1. Port test (`--compare` on every file)

**30 Nov: all 11 files PASS.** The largest differences between the live block and Python:
- x̂ 6.3e-10 m;
- ẋ̂ 1.9e-9 m/s;
- angle 1.0e-8 rad;
- angle rate 7.3e-8 rad/s.

**1 Dec: all 5 observer files PASS,** with a largest angle-rate difference of 1.0e-7 rad/s.
- **One sign tie,** in `run10_damp_k02_dirty_v2` at 24.858 s.
  - The sliding term k_s sign(e) met an |e| of 2e-11, and the live block's round-off took the other
    sign from Python's.
  - That is worth exactly 2 k_s dt = 0.4 mm/s on the cart velocity estimate.
  - `frozen_observer.py --compare` now follows such ties and reports them apart from mismatches.
    After following this one, the file agrees to round-off throughout.
- **The flag test file** is not a port-test file: the live block ran with NaN parameters on purpose.

Apart from that one tie, the differences are round-off from the `%.9g` export. The live block
computed exactly the frozen observer in every run, including the runs where it was in control.

## 2. Who was in control (checked from the logged command, not just the notes)

I matched the logged command sample by sample against u = u_exc − 1.5 x − 2.0 v_x + K_θ w_θ, using
each velocity source. In every run the fitted gains came out at exactly −1.5, −2.0 and K_θ, and the
residual is below 1 µV.

| Run | In control |
|---|---|
| run8_twotone_dirty_v2 (30 Nov) | dirty, whole run |
| run8_twotone_obs (30 Nov) | dirty 0–10.5 s, then the **observer** (cart) |
| run10_k02/k04_dirty_v2 (1 Dec) | dirty, cart and angle |
| run10_k02/k04_obs_v2 (1 Dec) | **observer**, cart and angle, from t = 0 |
| run11_largeswing_trial2 (1 Dec) | dirty (K_θ = 0) |
| 30 Nov run9 / run10 / run11 (superseded) | as named; run9_obs switched to the observer at 10.5 s |

## 3. Velocity accuracy against the zero-phase reference

- **Reference:** Savitzky–Golay, cubic, 0.301 s; its own error is about 2 mrad/s.
- **Windows:** two-tone 25–50 s; 1 Dec swing runs from 1 s after the release.
- **Columns:** "< / > 10 Hz" splits the error into lag/bias and noise. Lag is positive when the
  estimate is late.

**Pendulum rate [mrad/s]**

| Run (in control) | Observer total | < 10 Hz | > 10 Hz | lag | Dirty total | < 10 Hz | > 10 Hz | lag |
|---|---|---|---|---|---|---|---|---|
| twotone_dirty_v2 (dirty) | 18.7 | 18.6 | 1.7 | 0 ms | 57.2 | 36.2 | 43.9 | 16 ms |
| twotone_obs (observer) | 19.5 | 19.4 | 1.3 | 0 | 54.4 | 31.7 | 44.0 | 16 |
| k02_dirty_v2 (dirty) | 29.5 | 29.4 | 2.0 | 0 | 61.1 | 42.3 | 43.8 | 12 |
| k02_obs_v2 (observer) | 36.2 | 36.1 | 1.9 | 0 | 61.1 | 42.5 | 43.7 | 14 |
| k04_dirty_v2 (dirty) | 32.7 | 32.5 | 2.5 | 0 | 52.4 | 26.6 | 44.8 | 5 |
| k04_obs_v2 (observer) | 41.8 | 41.7 | 1.7 | 0 | 55.1 | 32.1 | 44.6 | 10 |
| largeswing_trial2 (dirty) | 30.9 | 30.8 | 1.7 | −1 | 290 | 287 | 45 | 19 |

Gains are 0.99–1.01 for both sources.

The observer's error is almost all below 10 Hz: a slow model error, mainly the missing pendulum
friction. The dirty derivative's is half noise and half lag.

**Cart velocity [mm/s]**
- **Two-tone:** observer 2.9 in shadow and 5.5 in control, against dirty 8.7–8.9 with an 18 ms lag.
- **1 Dec swing runs** (the cart nearly still): observer 2.2–5.5, dirty 2.8–4.5. Here the observer is
  **not** better (section 7).

## 4. Closed loop: dirty vs observer in control

### Centring loop, two-tone A = 0.35, window 15–50 s (30 Nov)

| | Dirty in control (dirty_v2) | Observer in control (obs) | Simulation prediction |
|---|---|---|---|
| Cart peak-to-peak [m] | 0.369 | 0.366 | same (0.26 m peak, both) |
| Cart std about its mean [m] | 0.123 | 0.123 | same |
| Cart mean [m] | −0.060 | −0.090 | 0 |
| Cart minimum [m] | −0.265 | **−0.292** | −0.26 |
| ... minimum in 0–8.4 s, dirty in control in BOTH runs | −0.267 | **−0.291** | – |
| Chatter, RMS of command change [mV/ms] (the sim's metric) | 3.39 | 0.53 (**6.4× lower**) | 3.29 vs 0.61 (5.4×) |
| Chatter, RMS of command above 10 Hz [mV] | 2.42 | 1.10 (2.2× lower) | not computed |
| Pendulum rate error of the source in control [mrad/s] | 57.2 | 19.5 | 52 vs 13 |

The observer run sat about 3 cm further negative and reached −0.292 m. It did this already in its
first cycle, before the switch, so this is run-to-run drift of the cart's centre, not the observer.
The travel itself is the same, as predicted.

### Swing damping, clean pairs (1 Dec)

- **Both runs of each pair are from the same session,** started still, lifted by hand and released at
  22–26°.
- **The main measure** is the measured time from the last peak at 12° or above to the swing staying
  below 5°.
- **Command metrics** start at the release.

| K_θ | Source | Released at [°] | 12° → below 5°, measured [s] | Release → below 5° [s] | Swing left at 40 s [°] | Decay rate, 12–4° [1/s] | Cart travel [m] | Peak command [V] | Chatter [mV/ms] | Chatter > 10 Hz [mV] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | dirty | 26.0 | **7.9** | 12.2 | 1.8 | 0.103 | 0.043 | 0.35 | 9.05 | 9.04 |
| 0.2 | observer | 22.5 | **11.0** | 14.6 | 2.0 | 0.079 | 0.030 | 0.32 | **0.50 (18×)** | 1.29 (7×) |
| 0.4 | dirty | 24.1 | **5.9** | 7.9 | 1.3 | 0.171 | 0.080 | 0.60 | 15.8 | 18.1 |
| 0.4 | observer | 24.9 | **6.0** | 8.6 | **3.7** | 0.100 | 0.071 | 0.53 | **0.69 (23×)** | 1.54 (12×) |

- **K_θ = 0.2:** the observer was 39% slower from 12° to 5°.
- **K_θ = 0.4:**
  - the time to 5° was the same;
  - below about 4° the observer loop stopped damping, leaving a 3.7° swing against 1.3°;
  - that stall pulls its 12–4° fitted rate down, so at K_θ = 0.4 the measured time is the fairer
    number.
- **A likely cause for both, not tested:** the dirty derivative's noise dithers the cart through its
  static friction, so the cart answers small commands. The observer's smooth command at small swings
  (0.4 × 0.35 rad/s ≈ 0.14 V) is below what moves the cart.

**Against `closed_loop_sim.py`**, with the same metrics, released from 17°:

| | Rig, 1 Dec pairs | Simulation |
|---|---|---|
| Chatter ratio, dirty / observer, at K 0.2 / 0.4 | 18× / 23× | 17× / 23× |
| Centring chatter ratio (30 Nov) | 6.4× | 5.4× |
| 12° → 5°, dirty / observer, at K 0.2 [s] | 7.9 / 11.0 | 8.1 / 8.9 |
| 12° → 5°, dirty / observer, at K 0.4 [s] | 5.9 / 6.0 | 4.1 / 5.1 |
| Residual swing with the observer | 2–4° (stops decaying) | none (keeps decaying) |

- **Chatter:** confirmed almost exactly.
- **Damping times:** in the predicted range. The observer is somewhat weaker than the dirty
  derivative (simulation 10–25% slower, rig 0–39%).
- **What the simulation misses:** the stall at small swings, since its friction model has no true
  static friction.
- **The days differ.** On 30 Nov the same gains damped 1.3–4× more slowly than on 1 Dec, in the
  dirty-in-control runs too, which the angle zero does not affect. So the rig itself varies between
  days, which is why only same-session pairs are compared.

### 30 Nov damping runs (superseded, for reference)

| K_θ | 12° → <5°, measured, dirty / observer [s] | Chatter, dirty / observer [mV/ms] |
|---|---|---|
| 0 (free swing, run9) | never: 12.5° / 11.9° left at 40 s | 0.55 / 0.33 |
| 0.1 | never: 6.3° / 7.6° left at 40 s | 5.95 / 0.43 (14×) |
| 0.2 | 21.2 / 17.2 | 10.1 / 0.44 (23×) |
| 0.4 | 6.5 / 8.5 | 17.2 / 0.57 (30×) |

K_θ = 0 and 0.1 were not repeated. They show that the free swing hardly decays (0.006–0.009 per s,
against 0.064 in the simulated plant), and that 0.1 is too weak on this rig.

## 5. Large swing (run11_largeswing_trial2, 1 Dec)

- **The record is complete:** 60 001 rows, 60.000 s, no time gaps, no NaN, and the flag 0 throughout.
- **The run:** started still, then held by hand near 164° from about 1.4 s to 3.7 s and released.
  - The first free swing reached 123°, decaying to 28° at 60 s.
  - Dirty derivative in control, K_θ = 0.

| Swing amplitude | Time [s] | Observer | % of rate RMS | Dirty | Rate RMS | Observer angle residual |
|---|---|---|---|---|---|---|
| 20–40° | 34.1 | 27 mrad/s | 1.3% | 226 mrad/s | 2.1 rad/s | 4.9 mrad |
| 40–60° | 13.3 | 29 | 0.9% | 321 | 3.1 | 3.6 |
| 60–90° | 5.7 | 40 | 0.9% | 429 | 4.4 | 5.0 |
| 90–125° | 2.0 | 62 | 1.0% | 498 | 5.9 | 7.2 |

- **The frozen model holds to 123°.** The observer stays at about 1% of the swing rate at every
  amplitude. The dirty derivative is 8–11× worse at these speeds, mostly from its 19 ms lag.
- **The 30 Nov run agreed,** with an offline zero correction: 25–44 mrad/s up to 70°.
- **During the hand hold** the observer was off by up to 1 rad/s. That is expected: the hand applies a
  torque the model doesn't know about. Afterwards it was back to normal within about 0.5 s, with
  isolated peaks above 0.1 rad/s for 1.7 s.

## 6. Suspicious items checked

- **Time gaps:** none. Every step is exactly 1 ms in all 17 files.
- **Cart near ±0.3 m:** only run8_twotone_obs (30 Nov), minimum −0.292 m. It reached −0.291 m before
  the switch, so it is drift of the cart's centre, not the observer. Recentre the cart, or use
  A = 0.30, before repeating that run.
- **obs_flag is really logged.** In `run12_flagtest` (parameters set to NaN, rig at rest), obs_flag
  reads 2 in all 20 001 samples, and the estimates are constant.
  - The switch back to `p_obs` was not recorded, so recovery is shown only by `check_obs_step` test 3
    in MATLAB.
  - Make sure the parameter block is back to `p_obs` before the next run. The other 1 Dec runs all
    show flag 0, so they were made with the correct parameters.
- **Flags in normal running:** 0 in all 700 014 closed-loop samples (480 009 on 30 Nov, 220 005 on
  1 Dec), and no NaN.
- **Start-up transients:**
  - On 1 Dec (started still), the observer was off by 0.30–0.39 rad/s during the hand lift, and back
    within 0.3–0.6 s of release.
  - On 30 Nov (started mid-swing), it started 1.0–1.9 rad/s off and settled in 0.5 s, without a
    command kick.
- **Stalled cart:** after the swing dies down, the cart stops a few cm off centre. The centring
  command there (about 0.05–0.08 V) is below what moves the cart.

## 7. Where the observer is NOT better

- **Damping, measured on the clean 1 Dec pairs:**
  - 39% slower from 12° to 5° at K_θ = 0.2;
  - at K_θ = 0.4 equally fast to 5°, but leaving a 3.7° residual swing against 1.3°.
- **Cart velocity with the cart nearly still:** observer 2.2–5.5 mm/s, dirty 2.8–4.5 mm/s. It is worse
  in k04_obs_v2 (5.5 vs 4.5). The error is a slow bias, consistent with unmodelled static friction.
- **Pendulum rate on small swings:** 29–42 mrad/s, only 1.3–2.1× better than the dirty derivative,
  because of the missing pendulum friction in the model. The advantage grows with speed: 3× in the
  centring loop, 9× on the large swing.

## 8. Results summary (for the report and slides)

**Table A: centring loop (two-tone, A = 0.35, 15–50 s; 30 Nov)**

| | Dirty derivative in control | Frozen E observer in control |
|---|---|---|
| Pendulum rate error | 57 mrad/s, 16 ms lag | 19 mrad/s, 0 ms lag |
| Cart velocity error | 8.7 mm/s, 18 ms lag | 5.5 mm/s, 1 ms lag |
| Cart travel, peak-to-peak | 0.369 m | 0.366 m |
| Command chatter (RMS change) | 3.39 mV/ms | 0.53 mV/ms (6.4× lower) |
| Flags / NaN | – | 0 / 0 |

**Table B: swing damping, clean same-session pairs (1 Dec)**

Controller: u = −1.5 x − 2.0 v_x + K_θ w_θ, both velocities from the named source.

| K_θ | Source | 12° → below 5° | Swing left at 40 s | Peak command | Command chatter |
|---|---|---|---|---|---|
| 0.2 | dirty / observer | 7.9 / 11.0 s | 1.8° / 2.0° | 0.35 / 0.32 V | 9.05 / 0.50 mV/ms (18×) |
| 0.4 | dirty / observer | 5.9 / 6.0 s | 1.3° / 3.7° | 0.60 / 0.53 V | 15.8 / 0.69 mV/ms (23×) |

**Table C: large swing (1 Dec), pendulum rate error by amplitude**

| Amplitude | 20–40° | 40–60° | 60–90° | 90–125° |
|---|---|---|---|---|
| Frozen E observer | 27 mrad/s (1.3%) | 29 (0.9%) | 40 (0.9%) | 62 (1.0%) |
| Dirty derivative | 226 | 321 | 429 | 498 |

**Conclusions.**
- In the closed loop, the frozen E observer ran without a single flag or NaN for 700 000 samples
  (about 12 minutes). It is exact to its offline model, and accurate to about 1% of the swing rate up
  to 123°.
- Used for control, it gave the same cart travel with 6–23× less command chatter, as the simulation
  predicted.
- It damped the swing somewhat more weakly than the dirty derivative:
  - 39% slower to 5° at K_θ = 0.2;
  - equal at K_θ = 0.4, but with a 4° residual swing.
  
  The likely reason is that its smooth command no longer shakes the cart past static friction at
  small amplitudes.
- Its cart-velocity estimate is no better than the dirty derivative when the cart is almost still.

**The 26 Nov NaN.**
- **The flag wire is now proven live,** so flag 8's silence is real evidence.
- **The command-term tanh is ruled out.**
  - At the failing step on 26 Nov, its argument was 63.3.
  - On 30 Nov and 1 Dec, the same library tanh was called with arguments in 44–64 18 349 times, and
    above 64 another 5 706 times, without a single NaN.
- **The friction-term tanh calls are very unlikely.** Their arguments at the failing step were only
  5.2 and 3.2.
- **v2's own arithmetic never produced a non-finite value.** Flag 4 never fired.
- **The cause stays unattributed.** It is most likely something specific to the v1 build or that run,
  not a numerical property of the observer.

## 9. Ready for Station 6 (upright balancing in the vendor's PendStabPD)?

> **Done on 1–2 Dec:** see section 11. The vendor run, the flag test and the still-start rule
> below were all carried out.

**Not yet: two steps away, and both are on the vendor side.**
- **What is ready:** the observer as a velocity source.
  - exact to the Python model;
  - live flag wire proven;
  - no flags or NaN in 12 minutes;
  - stable in every loop tried;
  - accurate to 1% up to 123°;
  - 6–23× quieter.
- **The still-start procedure works:** on 1 Dec the zero was correct to within 0.4°.

Needed first:

1. **Photos or screenshots of PendStabPD:**
   - the top level, and the inside of the Stabilizing controller: the gains, and which blocks compute
     the cart and angle velocities (their time constants);
   - how the angle is measured from upright (any `mod`/wrap, offset, sign);
   - the catch or switch-on threshold;
   - any saturation.
2. **One 20 s run of PendStabPD exactly as supplied**, logged with `export_run`, model started with the
   pendulum hanging still, pendulum lifted and caught by hand. This gives:
   - the upright convention;
   - the signs;
   - whether the vendor controller balances this rig;
   - whether the encoder angle stays continuous through upright. obs_step needs a continuous angle:
     a 2π wrap would be a huge step for the observer.
3. **My check:** I then put the vendor's gains with the observer in `balance_sim.py`, and you add the
   observer to their model with the switches, as in §6 of the lab plan.

**For balancing specifically,** keep the cart-velocity result in mind: near standstill the observer
is no better than the dirty derivative, and the 1 Dec stall shows static friction matters for small
corrections.
- Start balancing with the observer on the angle rate only.
- Keep the vendor's own cart velocity until the angle switch has held for 20–30 s.

## 10. Online vs frozen learning, all observers (offline replays, 1 Dec data)

**These are offline replays of the recordings, not live runs.**

- **Setup.**
  - Every model (A–E, plus E-phys, the deployed frozen E) starts from its parameters trained on
    run4_twotone_trial2.
  - The command is clipped to ±2.5 V.
  - Online learning starts when the vendor controller enables, or at the release on the swing runs,
    with C, D and E's memory emptied so the hand lift is never learned.
- **Details:** `results/rig_2026-12-01/online_vs_frozen/README.md`, script
  `experiments/run_online_vs_frozen.py`.

**Angle-rate RMSE in mrad/s, vendor balancing (6–29.8 s); swing runs as online/frozen:**

| Model | Frozen | Online | Swing runs, online / frozen | Verdict |
|---|---|---|---|---|
| A | 40.3 | 887 (hits its weight bound) | 1.29 | drifts |
| B | 42.8 | 65.6 | 1.21 (NaN on the large swing) | drifts |
| C | 41.0 | 41.3 | **0.88** | helps a little on swings, nothing on balancing |
| D | 44.0 | 55.3 | 1.12 | drifts |
| E / E-phys | 44.2 / 43.1 | **blows up within 1.2 s** | blows up in 5 of 5 | diverges with an empty memory; stable but no gain (±2%, or 23% worse on balancing) with the training memory kept |
| *Vendor filtered derivative* | *119.7* | | | |

- **Near upright, all frozen models are equal,** and about 3× better than the vendor's derivative. On
  the large swing only E and E-phys stay accurate (31–39 vs 480–840 mrad/s).
- **E's 2° angle offset:** online learning removes it (−32.6 → +4.6 mrad, with the memory kept). But
  the rate estimate, which the controller uses, gets 25% worse, and with an empty memory E blows up.
- **Conclusion:** keep E frozen on the rig.
- **A measurement note.** `run_rig_evaluation.py` scores each estimate against the current sample,
  though `update()` returns the estimate for the next one, a 1 ms lead. This replay aligns it. The
  earlier rig numbers from that script are slightly pessimistic on fast swings.

## 11. Upright balancing with the observer (run13–run16, 1–2 Dec)

Details: `results/rig_2026-12-02/summary.md`.

- **The setup:** the vendor's balancing controller, with its angle-rate term taken either from its
  filtered derivative or from the frozen E observer (−1.8 × est4).
- **Switched in while balanced (run15, 31 s):**
  - angle wobble 30–40% lower (std 3.8 vs 5.5–6.5 mrad), slow sway 3× lower;
  - cart motion 2.6× lower;
  - command chatter above 10 Hz 10× lower (18 vs 173–184 mV).
- **Used from the catch (run16):** it caught despite a 0.46 rad observer error after the hand lift,
  saturated the drive less than the vendor's catch, and settled as fast (about 1 s).
- **The costs:** a small faster oscillation near 2.5 Hz (within ±2 encoder counts), and less margin
  to a motor-gain error at the catch (11 N/V or more fails in simulation, against at least 16 N/V for
  the vendor's derivative).
- **The 1 Dec prediction that the catch would fail was wrong:** the simulated observer had been
  started in an inconsistent internal state.
