# Upright balancing with the frozen E observer (run13–run16, 1–2 Dec 2026)

**The controller:** the vendor's PendStabPD on the rig (`obsbal.mdl`):
u = −25 θ − 0.1 ∫θ − 1.8 θ̇ + 8 x + 0.3 ∫x + 4 ẋ, active while |θ| ≤ 0.2 rad.

**The angle damping term** −1.8 θ̇ comes either from the vendor's filtered derivative, or from the
frozen E observer as −1.8 × est4, chosen by a switch.
- In every observer run, the switch times and the applied term were recovered from the logged command,
  to within 3e-8 V.
- The live observer matched the offline model to within 7e-8 (port test), and its flag stayed 0.

**Scripts:** `experiments/analyze_vendor_run13.py`, `analyze_balance_obs_run15.py`,
`analyze_balance_obs_run16.py`. **Tables:** `sections.csv`, `run16_sections.csv`, `flips.csv`,
`run16_catch.csv`, `catch_prediction.csv`.

| Run | Angle D source | Angle wobble std [mrad] | Slow sway below 1 Hz [mrad] | Fast wobble above 1 Hz [mrad] | Cart std [mm] | Command above 10 Hz [mV RMS] |
|---|---|---|---|---|---|---|
| run13 | vendor | 6.4 | 5.9 | 2.1 | 19 | 184 |
| run14 | vendor (observer in shadow) | 6.3 | 5.8 | 1.9 | 19 | 175 |
| run15, before and after the switch | vendor | 6.5 / 5.5 | 6.0 / 5.0 | 2.0 / 1.9 | 19 / 17 | 173 / 179 |
| **run15, 31 s switched in** | **observer** | **3.8** | **1.9** | 3.1 | **7.4** | **18** |
| **run16, from the catch, 15–60 s** | **observer** | **4.6** | **2.2** | 3.9 | **12** | **19** |

**The switch.** In run15, switching to the observer while balanced caused a 1° transient (18 mrad);
switching back caused none.

**The catch on the observer (run16).**
- **The observer's error at the catch:** it was still 0.46 rad and 0.43 rad/s off after the hand lift.
- **The catch was gentler than with the vendor derivative:**
  - the command went beyond ±2.5 V for 4 ms, against 18–40 ms;
  - the cart stayed within 0.06 m of centre (the safety stop is at 0.3 m).
- **It settled as fast as the vendor catches:** within 20 mrad of its balancing level after 1.1 s,
  against 0.15–1.3 s.
- **An encoder-zero error, not the observer:** run16 balanced 0.8° off the logged zero throughout.
  The pendulum was not quite at rest at the start. The observer adds no bias (mean D term −0.1 mV).

**The prediction, corrected.**
- **What went wrong on 1 Dec:** the simulation predicted that catching on the observer would fail.
  It started the observer with the right angle and rate errors but zeroed its auxiliary filter states.
- **Corrected:** started from the observer's full state, taken from a replay of the recording, the
  simulated catch succeeds for all three recorded catches. It reproduces run16's command minimum
  exactly (−2.58 V).
- **The margin:** catching on the observer fails at a motor gain of 11 N/V or more (measured 8–9 N/V);
  the vendor derivative catches up to at least 16 N/V. So catching on the observer is repeatable,
  not luck, but has less margin. The vendor derivative remains the safer default for the catch.

**Report paragraph.**

> We replaced the angle-rate term of the rig vendor's balancing controller with the estimate of the
> frozen hybrid observer (E). The observer ran on the lab PC at 1 kHz. It agreed with its offline
> implementation to within 1e-7, and raised no fault flag in any run.
>
> With the observer switched in during balancing (run15, 31 s), the pendulum's wobble fell by 30–40%
> (std 3.8 vs 5.5–6.5 mrad), and its slow sway by a factor of 3. The cart moved 2.6× less. The
> command chatter above 10 Hz fell tenfold (18 vs 173–184 mV), because the observer's rate estimate
> has no lag and a quarter of the noise of the vendor's filtered derivative.
>
> The same controller also caught the pendulum with the observer in place from the start (run16). It
> did so despite the observer being 0.46 rad off at the catch, after the unmodelled hand lift. It
> saturated the drive less than the vendor's own catch, and settled as quickly (about 1 s).
>
> The cost is a small faster oscillation near 2.5 Hz, within ±2 encoder counts, and a smaller
> margin: in simulation, catching on the observer tolerates motor-gain errors up to about 30%,
> against at least 100% for the vendor's derivative. A first simulation had predicted that the catch
> would fail. That came from starting the simulated observer in an inconsistent internal state;
> corrected, it reproduces the recorded catch.
