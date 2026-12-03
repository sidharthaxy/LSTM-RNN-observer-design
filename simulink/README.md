# Simulink models used on the rig (Nov–Dec 2026)

> **These models are built from Feedback Instruments' vendor models** and contain Feedback's encoder
> and DAC blocks; see "Vendor-derived content" below. They are kept here so that the lab sessions can
> be reproduced. The step-by-step account of how they were used is [RIG_GUIDE.md](../RIG_GUIDE.md).

## Requirements

- **Software:** MATLAB **R2009a** with Simulink, **Real-Time Windows Target** (Real-Time Workshop)
  and Embedded MATLAB. The models are saved in R2009a's `.mdl` format and are run in External mode
  (fixed step, `ode1`, 1 ms).
- **Feedback Instruments 33-936S software:** the *Feedback* block library (the "Feedback Encoder" and
  "DAC Unit for Feedback Experiments" blocks and their mask images), and an **Advantech PCI-1711** I/O
  board.
- **Files from this repository** in the working folder:
  - `scripts/rig/obs_step.m`, the observer (its code is also embedded in the Embedded MATLAB block);
  - `scripts/rig/frozen_e_params.m`, which defines `p_obs`; run it first;
  - `scripts/rig/export_run_obs.m` for logging;
  - for `obsloop`, the excitation `u_run4`
    (`A_twotone = 0.35; t = (0:0.001:50)'; u_run4 = [t, A_twotone*(2*sin(1.5*t) + 1.2*cos(3*t))];`).

## The models

| Model | What it is | Used for |
|---|---|---|
| `obsrec.mdl` | The recording model of 6 Nov. The Feedback encoder and DAC blocks, the cart-centring loop (2.03 s + 1.5)/(0.02 s + 1) on (0 − x), the excitation from the workspace, and a To Workspace logger. No observer. | `data/rig/` (runs 1–7) |
| `obsloop.mdl` | A copy of `obsrec` with the observer and a closed hanging loop. | `data/rig_2026-11-26`, `-11-30`, `-12-01` (runs 8–12) |
| `obsbal.mdl` | A copy of the vendor's balancing model PendStabPD with the observer. | `data/rig_2026-12-01/run13`, `data/rig_2026-12-02` (runs 14–16) |
| `swingrec.mdl` | A copy of the vendor's swing-up and hold model SwingHoldPendulumExtra, with logging added. No observer. | `data/rig_2026-12-03` (runs 17–18) |

**obsloop's loop:** u = u_exc + 1.5 (x_des − x) − 2.0 v_x + K_θ w_θ.

**obsbal's controller (vendor):** u = −25 θ − 0.1 ∫θ − 1.8 θ̇_f + 8 x + 0.3 ∫x + 4 ẋ_f, in an Enabled
subsystem active while |θ| ≤ 0.2 rad, with a safety stop at |x| > 0.3 m.
- The cart position gain is 8 V/m as identified from the logs; the mask shows 3.
- Each D path is gain → du/dt → 1e4/(s² + 70.7 s + 1e4).

**swingrec's controllers (vendor; gains from the masks, confirmed exactly by fits to the logs):**
- **Hold**, active in the stabilisation zone (wrapped angle within 0.2 rad of upright, on either the 0
  or the 2π side): u = −25 θ − 0.2 ∫θ − 1.5 θ̇_f + 7 x + 0.5 ∫x + 4 ẋ_f. This is PendStabPD's structure
  with different gains (PendStabPD: −25, −0.1, −1.8, +8, +0.3, +4). The integrators and D filters
  restart each time the hold enables.
- **Swing-up**, outside the zone: an initial 0.15 V push, then a voltage that depends on the angle
  with its sign switched by the filtered angular velocity and by whether the pendulum is above or below
  horizontal (energy pumping), plus a cart PID of 0.5 / 0.05 / 0.
- **Safety:** the run stops at |x| > 0.4 m.
- **Logging:** a Mux of cart position, angle, command and the zone flag (through a Data Type
  Conversion) into `simout`. `export_run(name, simout.time, simout.signals.values, [1 2 3])` writes
  only the first three, so **the zone flag is not in the CSVs** of runs 17–18. To keep it, export
  column 4 as well.

## How the observer is wired (`obsloop`, `obsbal`)

- **The block:** an Embedded MATLAB Function block, `[est, flag] = obs_step(x_m, ang_logged, u_prev_V, p)`.
- **Its inputs:**
  - the encoder block's cart position [m] and raw angle [rad] (π hanging at start);
  - `p` from a Constant block with value `p_obs`;
  - `u_prev_V`, the **total command** [V], through a **Saturation of ±2.5 V** (the DAC's clip; the
    Simulink default ±0.5 V must be changed) and then a **Unit Delay** (1 ms). The delay breaks the
    algebraic loop: the block's output is the estimate before its update.
- **Placement in `obsbal`:** the block sits **outside** the Enabled subsystem, so it runs from model
  start, and its est 4 enters the subsystem as an input.
- **Its outputs:** est = [x̂, ẋ̂, θ̂, θ̂̇] in logged units, and `flag`. The flag codes add up:
  1 bad input, 2 bad parameters, 4 held step, 8 library tanh NaN.

**The switches.**
- **`obsloop`:** two Manual Switches choose v_x and w_θ, each from either the dirty derivative
  s/(0.02 s + 1) or the observer (est 2, est 4). The dirty angle filter is fed (angle − π).
- **`obsbal`:** PID1 is left as supplied, because its mask refuses D = 0.
  - Inside the controller, a copy of the vendor angle D path, (0 − θ) → 1.8 → du/dt → filter, is
    subtracted from −1.8 × est4.
  - A Manual Switch chooses between Constant 0 (vendor) and that difference, and its output is added
    to PID1's output before Add1.
  - With the switch on the observer, the angle D term is exactly −1.8 × est4. The copy restarts at
    enable, as the vendor's path does, so this holds from the first sample of a catch.

**Logging.** A Mux into To Workspace `simout`, exported with `export_run_obs(name, simout.time, simout.signals.values, 1:10)`:
- x, raw angle and command (before the clip);
- est 1–4;
- two velocity columns: the dirty derivatives in `obsloop`, or the vendor-style filtered velocities in
  `obsbal` (their headers still say `x_dot_dirty`, `angle_dot_dirty`);
- the flag.

**Checks.**
- `check_obs_step.m` must print ALL PASS before building.
- After each run, `python scripts/rig/frozen_observer.py --compare <csv>`. Use `--u-clip 0.5` for run14,
  which still had the default Saturation limits.

**Procedure for every run:** start with the pendulum hanging completely still. The encoder zero is
set at ▶, and upright is defined by it.

## Vendor-derived content

All four models contain, copied in full, Feedback Instruments' blocks:
- **The "Feedback Encoder Block":** a masked subsystem that reads the PCI-1711 digital I/O (latch,
  byte reads, counts → metres and radians). Its mask is titled "PCI1711 Lab I/O Board, Feedback
  Encoder".
- **The "DAC Unit for Feedback Experiments":** friction compensation, scaling and safety, the ±2.5 V
  saturation, and the analog output.
- **The mask graphics:** references to `FB-inst-blue2.jpg` and `bckg.bmp`, displaying "Feedback
  Instruments Limited". The images themselves are not embedded.

Beyond those blocks:
- **`obsrec.mdl`:** built on the vendor's cart-position template (the set-point, slider gain and
  sine-wave sources).
- **`obsbal.mdl`:** a copy of the vendor's PendStabPD. Its Enabled-subsystem logic, the two "PID
  Controller with D part filter" blocks, the pendulum velocity filter, and the Compare-To-Constant and
  Stop Simulation safety are all vendor-designed.
- **`swingrec.mdl`:** a copy of the vendor's SwingHoldPendulumExtra, entirely vendor-designed except the
  Mux, Data Type Conversion and To Workspace logging. Its `Creator` field holds the original author's
  account name.

**Ours:**
- the Embedded MATLAB observer block (the code of `scripts/rig/obs_step.m`);
- the Saturation and Unit Delay on its input, and the `p_obs` Constant;
- the Manual Switches, and the copied D path used to cancel the vendor's;
- the dirty-derivative filters and controller gains in `obsloop`;
- the Mux and To Workspace logging.

**The files also record:** the lab PC's account name ("NIT", in `Creator` and `LastModifiedBy`) and
the MATLAB install path.
