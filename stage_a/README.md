# Stage A: frozen observer for the swing-up model (offline preparation)

Stage A hands the swing-up model's hold controller over to the frozen Approach-E observer. Today that controller is the one in `swingrec`, a copy of SwingHoldPendulumExtra. The observer is E, trained on one swing-up recording with `gain_norm="inertia"`, frozen at the catch, and used in rigid-pendulum form (E-phys). After the handover, the hold's angle D term −1.5 θ̇_f becomes −1.5 × est 4. Everything else in the model is unchanged.

## Files

| File | What it is |
|---|---|
| `hold_check.py` | Rebuilds the logged command of runs 17–18 from the hold controller's gains and structure, including its D-path filter, and reports the error. |
| `sim_handoff.py` | Simulates the handover in the hold controller. Covers E and E-phys, 8 and 11 N/V, switching at the catch or 10 s after it, and with or without two taps. Compares with the vendor hold and with PendStabPD. Writes `results/stage_a/handoff.csv`, which is not committed. |
| `train_export.py` | Trains E on one swing-up recording, frozen at the catch, and writes the rigid-form parameters in the format of `scripts/rig/frozen_e_params.m`. |
| `check_export.py` | Reads the `.m` file back and checks it against the trained model on run17 and run16. Also writes `check_swingup_params.mat`. |
| `frozen_e_params_swingup.m` | **For the lab.** Sets `p_obs` (17×1), trained on run17 trial 3. |
| `check_swingup_params.m` | **For the lab.** Offline check of the parameters with `obs_step.m`. Prints PASS or FAIL. Safe for R2009a. |
| `check_swingup_params.mat` | **For the lab.** Contains 5 s of run17 trial 3 (22.0–27.0 s: the final swing and the catch) and Python's expected estimates. |

To regenerate the files:

```
python stage_a/hold_check.py
python stage_a/sim_handoff.py
python stage_a/train_export.py run17_swingup_trial3
python stage_a/check_export.py run17_swingup_trial3
```

## Recording used: run17 trial 3

- E was trained up to the catch at 24.706 s.
- Trials 1–3 hold equally often in the simulation.
- Trial 3 is best on every other measure:
  - Lowest observer rate error while balanced: 11.2 mrad/s (trial 2: 14–15).
  - Lowest wobble: 4.42 mrad.
  - Lowest chatter: 16.1 mV.
  - Best held-out prediction in the frozen-at-catch results: 0.5 s θ NMSE 0.0194.

## Step 1 verdict

**The simulation supports handing over in the swing-up model at 8 N/V. Switch about 10 s after the catch, not at the catch itself.**

- **The hold controller is confirmed.** It is u = −25 w − 0.2 ∫w − 1.5 ẇ_f + 7 x + 0.5 ∫x + 4 ẋ_f.
  - Each D path is gain → du/dt → 1e4/(s² + 70.7 s + 1e4), restarted at each enable.
  - It rebuilds every logged command of runs 17–18 to at most 1.4e-6 V, which is CSV precision.
  - PendStabPD's gains miss by 0.6 V.
- **Balanced counts** over the 4 recordings with a held catch (60 s each), from 12 = 3 trained trials × 4 catches:

  | | 8 N/V | 11 N/V |
  |---|---|---|
  | E or E-phys, switched at the catch | 12/12 | 0/12 (fall within 0.15 s) |
  | E or E-phys, switched at +10 s | 12/12 | 12/12 |
  | Vendor hold | 4/4 | 4/4 |

  - The vendor hold also fails fail1 in the simulation, as it did on the rig.
  - **Motor-gain margin when switching at the catch:**
    - 4/4 at 8.5 N/V.
    - 2/4 at 9 N/V.
    - 0/4 from 9.5 N/V up.
  - When switching at +10 s, it holds 4/4 at every gain up to 13 N/V.
  - The measured motor gain is 8–9 N/V. Switching at the catch has no margin; switching at +10 s does.
- **Taps:**
  - The first tap (−0.52 rad/s) is survived at 8 N/V by everything.
  - The second tap (+1.56 rad/s) knocks every hold-controller case out of the zone, the vendor included. On the rig, the vendor survived that tap with a 172 mrad peak, so the simulation is harsher than the rig for large taps.
  - At 11 N/V, E fails the first tap, but the vendor does not.
- **While balanced**, hold controller at 8 N/V, medians:

  | | Wobble (mrad) | Cart std (mm) | Chatter >10 Hz (mV) |
  |---|---|---|---|
  | E | 4.5 | 12.7 | 16.8 |
  | E-phys | 4.6 | 12.8 | 16.7 |
  | Vendor | 4.8 | 14.8 | 174 |

  - On the rig, the vendor gave 4.9–5.2 mrad, 16.5 mm and 136–141 mV.
  - So the observer is as steady as the vendor, with about 10× less chatter.
- **The same as with PendStabPD.** The earlier PendStabPD results (run16 catch) show the same pattern:
  - 6/6 at 8 N/V; at 11 N/V, half fail when switched at the catch and none fail at +10 s.
  - Wobble 5.1–5.2 mrad, chatter 17–18 mV.
  - The hold controller is slightly steadier.

## Lab steps

1. **Copy the files.** Copy `frozen_e_params_swingup.m`, `check_swingup_params.m` and `check_swingup_params.mat` into `C:\Feedback\Pendulum\Examples\obs`. `obs_step.m` must already be there; it is unchanged.
2. **Load and check the parameters.** In MATLAB, in that folder, run:
   ```
   frozen_e_params_swingup
   check_swingup_params
   ```
   - It must print `PASS`.
   - If it prints `FAIL`, stop. Do not run swingobs.
   - `frozen_e_params_swingup` sets `p_obs` in the workspace. It replaces the PendStabPD values from `frozen_e_params.m`, so run it again before every swingobs session.
3. **Build `swingobs` from `swingrec`.** Copy `swingrec.mdl` to `swingobs.mdl`, then wire the observer as in `obsbal` (see `simulink/README.md`):
   - **The block:** the Embedded MATLAB block `[est, flag] = obs_step(x_m, ang_logged, u_prev_V, p)`.
     - Place it **outside** the hold subsystem, so that it runs from model start through the swing-up.
     - Inputs:
       - the encoder's cart position and raw angle;
       - a Constant `p_obs`;
       - the **total command** (swing-up + hold), through a Saturation of **±2.5 V** and then a **Unit Delay** (1 ms).
     - The Simulink default saturation of ±0.5 V must be changed.
   - **The switch.** Inside the hold subsystem:
     - Take a copy of the vendor angle D path, (0 − w) → 1.5 → du/dt → 1e4/(s² + 70.7 s + 1e4), and subtract it from −1.5 × est 4. Est 4 enters the subsystem as an input.
     - A Manual Switch chooses between Constant 0 (vendor) and that difference. Add its output to the hold's command.
     - With the switch on the observer, the angle D term is exactly −1.5 × est 4.
     - The copy sits inside the subsystem, so it restarts at enable, as the vendor's path does.
   - **Logging:** log these columns in this order:
     1. x;
     2. raw angle;
     3. command (before the clip);
     4. est 1–4;
     5. the observer flag;
     6. the zone flag.

     Export every column. `swingrec`'s export dropped the zone flag, and the check in step 5 expects the estimates right after the command.
4. **Run it.**
   - Start with the pendulum hanging completely still.
   - Leave the switch on vendor through the swing-up and the catch.
   - Switch to the observer about **10 s after the catch**, once the hold has settled.
   - Switching at the catch has no margin above about 9 N/V in simulation. Do not try it until the +10 s handover has worked.
5. **After each run:** compare the live estimates with Python on the same inputs, and check that the observer flag stayed 0. `frozen_observer.py --compare` always uses the PendStabPD parameters, so pass the new ones explicitly:
   ```
   python -c "import sys; sys.path[:0]=['scripts/rig','stage_a']; import numpy as np; from pathlib import Path; from frozen_observer import compare_trace; from train_export import read_m; r = compare_trace(np.loadtxt('RUN.csv', delimiter=',', skiprows=1), p=read_m(Path('stage_a/frozen_e_params_swingup.m'))); print(r['max_diff'], 'PASS' if r['pass'] else 'MISMATCH')"
   ```
