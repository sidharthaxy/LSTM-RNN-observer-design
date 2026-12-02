# Vendor balancing run (run13_vendor_asis, 1 Dec 2026) and the observer in its D path

> **Correction, 2 Dec 2026 (run16).** The prediction below that the observer fails when used from the
> catch was wrong. On the rig, run16 caught and balanced with the observer from the first sample.
>
> **Why the simulation failed.** It gave the observer the logged angle and rate errors at switch-on
> (0.56 rad, 0.56 rad/s), but set its auxiliary filter states p_f and ν to zero. On the rig, those
> states have been tracking all along and are consistent with the error.
>
> **Corrected.** Started from the observer's full state, taken from a replay of the recording
> (`experiments/analyze_balance_obs_run16.py`), the simulated catch succeeds:
> - for run16's catch, run14's and even run13's fastest one (−1.5 rad/s);
> - with the command reaching −2.58 V, as on the rig.
>
> It still fails for a motor gain of 11 N/V or more (the vendor derivative catches up to at least
> 16 N/V), so catching on the observer has the smaller margin. See `results/rig_2026-12-02/summary.md`.

Script: `experiments/analyze_vendor_run13.py`. Tables: `velocities.csv`, `observer_residuals.csv`,
`terms_at_enable.csv`, `closed_loop_sim.csv`. Printout: `run_log.txt`. Figure: `velocities.png`.

## Data

- **The record:** 30 001 rows, 1 ms steps, no gaps, no NaN.
- **Angle:** continuous through upright, with no wrap (minimum −0.021 rad).
- **Controller on:** at 3.932 s (angle 0.199 rad), and it stayed on to the end. The command is exactly
  0 while the controller is off.
- **The −5.03 V peak** came 1 ms after switch-on, and the command stayed beyond ±2.5 V for 17 ms. It
  is the proportional term at the catch angle (25 × 0.199 = 4.99 V), not a derivative kick.
  - The vendor's derivative and filter start from zero at switch-on, so the D term needs about 20 ms
    to build up. Meanwhile the P term saturates the DAC.
  - Nothing happens at the end: the final catch by hand came after logging stopped.
- **Balanced, 6–30 s:**
  - angle ±12 mrad (±4 encoder counts), std 6.5 mrad;
  - the cart swings slowly ±2.5 cm with a period of about 3.4 s;
  - command std 0.25 V, mostly chatter from differentiating the coarse angle steps.

## The vendor controller, rebuilt and matched to the log

u = −25 θ − 0.1 ∫θ − 1.8 θ̇_f + **8** x + 0.3 ∫x + 4 ẋ_f reproduces the logged command to 6e-8 mV.
- **The cart position gain is 8 V/m, not 3.** With 3, the residual is 101 mV RMS.
- **Everything else is as read:** the derivative starts at 0 on enable, the filter output comes before
  its forward-Euler update, and the integrators start at 0.
- **Next time at the rig:** check the PID_x block, or whatever else feeds x into the sum.

## The observer in shadow (offline replay; command clipped to ±2.5 V)

| Window | Angle rate: observer error | Angle rate: vendor error | Notes |
|---|---|---|---|
| Hand lift | 346 mrad/s; angle estimate up to 0.62 rad behind | 39 mrad/s | The hand's torque is unknown to the model. |
| First second after the catch | 513 mrad/s | 115 mrad/s | Still recovering from the lift: 0.56 rad and 0.56 rad/s off at switch-on, settled about 2 s later. |
| Balanced, 6–30 s | 43 mrad/s (31 below 10 Hz, 25 above) | 120 mrad/s (34 below, 104 above) | Same slow accuracy, 4× less noise. Same sign as the vendor's (correlation 0.92 during the lift). No lag. |

- **Cart velocity while balancing:** observer 12.4 mm/s, vendor 11.9 mm/s, with the same noise. The
  observer brings no gain on the cart.
- **The angle derivative path's command while balancing:** vendor 0.22 V RMS (0.19 V of it above
  10 Hz), observer 0.09 V (0.05 V above 10 Hz).

**Near upright, the observer's rate estimate holds** once it has settled: there is no bias (mean
error 0.8 mrad/s). Its angle estimate sits a steady 33 mrad (1.9°) low. That comes from the constant
cart force f0 learned on hanging data, which acts through the upright coupling: with f0 = 0 the
offset disappears. The rate estimate is unaffected, and the angle estimate is not used.

## Closed-loop simulation of the vendor controller

- **Setup:** the plant from `balance_sim.py`, caught at the logged 0.199 rad and −1.49 rad/s.
- **Validation:** the vendor-as-supplied case reproduces the rig: command std 0.24 V (rig 0.25),
  angle std 5.1 mrad (6.5), cart std 16 mm (19).

| Case | Balanced? | Angle std [mrad] | Command chatter [mV/ms] | Notes |
|---|---|---|---|---|
| Vendor as supplied | yes | 5.1 | 26 | |
| Observer in angle D from the catch, already settled | yes | 3.1 | 9.4 | |
| **Observer in angle D from the catch, with the rig's error at switch-on** | **no: cart at 0.3 m after 0.6 s** | – | – | Unclipped command input: also no. |
| Vendor at the catch, observer switched in at +3 s | yes | 2.8 | 8.5 | 26 mrad bump at the switch |
| **Vendor at the catch, observer switched in at +10 s** | **yes** | **3.0** | **8.7** | no bump (0.07 mrad) |
| Observer in both D paths, already settled | yes | 3.4 | 9.9 | |
| Motor 5 N/V, observer switched in at +10 s | yes | 12.3 (vendor alone 8.8) | 11 | |
| Motor 12 N/V, observer switched in at +10 s | yes | 6.2 (vendor alone 3.2) | 13 | Fails if the observer is used from the catch. |

The simulated plant has more pendulum friction than the rig, so it is somewhat optimistic about
stability.

## Verdict: GO for the angle derivative path, with these conditions

1. **Catch with the vendor's derivative** (switch on the vendor side). Never have the observer
   selected at the catch: after a hand lift it is 0.5 rad off for about 2 s.
2. **Switch only after 10 s or more of balancing,** once the scope shows est 3 following the angle
   with a steady offset of about 0.03 rad, and est 4 overlaying the vendor rate.
3. **The observer branch is Gain(−1.8) × est4, not just −est4.** The vendor applies the D gain before
   du/dt, so the signal at the switch is −1.8 θ̇_f. (The cart equivalent would be −4 × est2.)
4. **Place obs_step outside the Enabled subsystem,** running from model start, with est4 entering the
   subsystem as an input. Inside, it would start with a stale or zero state at enable.
5. **Feed the observer the command after a Saturation of ±2.5 V,** then the Unit Delay. The DAC clips
   there; it made little difference here (17 ms), but it is the real input.
6. **Leave the cart derivative path on the vendor.** The observer is no better on the cart, and the
   motor-gain margin is smaller with both paths switched.
7. **If the wobble grows,** flip back at once. If the controller ever switches off (pendulum beyond
   0.2 rad), flip to the vendor side before any new catch.

**Integrators and enable logic:** no bad interaction found.
- The integrators act on the measured θ and x, not on the velocities, and their gains are small.
- The enable logic matters only through point 4, and through the D term's 20 ms build-up at the catch,
  which the vendor already has.
