#!/usr/bin/env python3
"""
Frozen Approach-E observer for the real-time rig (lab session of 26 Nov 2026).

E's online learning cannot run in the lab PC's Simulink (MATLAB R2009a, Real-Time Windows Target).
What can: E's observer equations with its model *frozen* at parameters learned offline from a
recording. This module

  1. learns E's 17 model parameters on one recording with the rig settings of
     experiments/run_rig_evaluation.py and exports them (--export);
  2. implements the frozen observer with explicit scalar formulas, exactly as scripts/rig/obs_step.m
     does, and checks the model against src/observers/el_linear_model.py to machine precision;
  3. replays the frozen observer on every recording and scores it like README §12.5.4 (--replay);
  4. writes a reference trace for checking obs_step.m in MATLAB (--reference).

Model (q = [x, theta], theta = pi hanging, 0 upright; u = force on the cart [N]):
    M(theta) q_ddot + C(q, q_dot) q_dot + G(theta) + F(q_dot) + [f0, 0] = [u + k_u tanh(u / 0.05), 0]
    M = [[m11, m12], [m12, m22]],  m_e = W[0,e] + W[1,e] cos(theta) + W[2,e] sin(theta)
    C q_dot = dM/dtheta * theta_dot * q_dot - 1/2 [0, q_dot^T dM/dtheta q_dot]
    G = [0, -w1 sin(theta) + w2 cos(theta)]      (potential w1 cos(theta) + w2 sin(theta))
    F = [dv1 x_dot + dc1 tanh(x_dot / 0.01), dv2 theta_dot + dc2 tanh(theta_dot / 0.05)]
Parameter vector p (17), in the order of LinearELModel: W[:, m11], W[:, m12], W[:, m22] (3 each,
features [1, cos, sin]), w1, w2, dv1, dv2, dc1, dc2, f0, k_u.

Observer (README §5, E's gains: alpha 4, k_r 8, k_s 0.2, sgn), forward Euler at 1 kHz:
    q_tilde = y - q_hat,  eta = p_f - (alpha + k_r) q_tilde,  e = q_tilde + nu
    chi = -(3 alpha + k_r) eta + (2 - alpha^2) q_tilde - nu
    q_hat     += dt q_dot_hat
    q_dot_hat += dt (Phi(q_hat, q_dot_hat, u) + k_s sgn(e) + chi)
    p_f       += dt (-(k_r + 2 alpha) p_f - nu + ((alpha + k_r)^2 + 1) q_tilde)
    nu        += dt (p_f - alpha nu - (alpha + k_r) q_tilde)
In the loop, Simulink needs the observer's output not to depend on the same step's command (an
algebraic loop otherwise): obs_step.m outputs the estimate *before* the update and uses the command
of the previous step (a one-sample delay, 1 ms). The replay here does the same (--delay, default on).

Rig units: logged angle reads pi hanging and grows towards the other side (angle_sign = -1), so
theta = 2 pi - angle_logged and theta_dot_logged = -theta_dot; u [N] = 8 N/V x command [V].

Usage:
    python scripts/rig/frozen_observer.py --export run4_twotone_trial2     # learn and export p
    python scripts/rig/frozen_observer.py --replay                         # score on all recordings
    python scripts/rig/frozen_observer.py --reference run4_twotone_trial3  # trace for check_obs_step.m
    python scripts/rig/frozen_observer.py --compare data/rig_2026-11-30/run8_loop_twotone_obs.csv
                                           # live vs Python; sign ties are reported apart from mismatches
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.benchmark.models import make_observer  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from src.observers.el_linear_model import LinearELModel  # noqa: E402
from src.observers.hybrid_observer import HybridObserver  # noqa: E402
from src.rig.rig_data import as_dataset, load_folder  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = ROOT / "data" / "rig"
PARAMS_JSON = HERE / "frozen_e_params.json"
PARAMS_M = HERE / "frozen_e_params.m"
OUT = ROOT / "results" / "frozen_observer"
ALPHA, K_R, K_S = 4.0, 8.0, 0.2
V_C = (0.01, 0.05)          # Coulomb smoothing velocities [m/s, rad/s]
U_EPS = 0.05                # smoothing of the drive-compensation sign [N]
N_PER_V = 8.0


# ---------------------------------------------------------------------- model, explicit
def accel(p: np.ndarray, q: np.ndarray, qd: np.ndarray, u: float) -> np.ndarray:
    """Phi = M^-1 (B u + k_u B tanh(u/eps) - C q_dot - G - F - F0), all scalar arithmetic."""
    c, s = np.cos(q[1]), np.sin(q[1])
    m11 = p[0] + p[1] * c + p[2] * s
    m12 = p[3] + p[4] * c + p[5] * s
    m22 = p[6] + p[7] * c + p[8] * s
    d11 = -p[1] * s + p[2] * c                     # d m / d theta
    d12 = -p[4] * s + p[5] * c
    d22 = -p[7] * s + p[8] * c
    xd, td = qd[0], qd[1]
    cor_x = (d11 * xd + d12 * td) * td
    cor_t = (d12 * xd + d22 * td) * td - 0.5 * (d11 * xd * xd + 2.0 * d12 * xd * td + d22 * td * td)
    g_t = -p[9] * s + p[10] * c
    f_x = p[11] * xd + p[13] * np.tanh(xd / V_C[0]) + p[15]
    f_t = p[12] * td + p[14] * np.tanh(td / V_C[1])
    tau_x = u + p[16] * np.tanh(u / U_EPS) - cor_x - f_x
    tau_t = -cor_t - g_t - f_t
    det = m11 * m22 - m12 * m12
    return np.array([(m22 * tau_x - m12 * tau_t) / det, (-m12 * tau_x + m11 * tau_t) / det])


class FrozenObserver:
    """The observer of obs_step.m. Inputs and outputs in the repo convention (theta = pi hanging)."""

    def __init__(self, p: np.ndarray, delay: bool = True) -> None:
        self.p, self.delay = np.asarray(p, dtype=np.float64), delay
        self.q = None
        self.u_prev = 0.0

    def snapshot(self) -> tuple:
        """The full internal state, for restore() (used by compare() to follow sign ties)."""
        if self.q is None:
            return (None,)
        return (self.q.copy(), self.qd.copy(), self.pf.copy(), self.nu.copy(), self.u_prev)

    def restore(self, s: tuple) -> None:
        if s[0] is None:
            self.q = None
            return
        self.q, self.qd, self.pf, self.nu = (v.copy() for v in s[:4])
        self.u_prev = s[4]

    def step(self, y: np.ndarray, u: float, sgn: np.ndarray | None = None) -> np.ndarray:
        """Returns [x_hat, x_dot_hat, theta_hat, theta_dot_hat], then advances one step (as obs_step.m).
        sgn: optional replacement for sign(e) in this step (compare() uses it to follow a sign tie);
        the argument e of the sign is kept in self.last_e."""
        y = np.asarray(y, dtype=np.float64)
        if self.q is None:
            self.q, self.qd = y.copy(), np.zeros(2)
            self.pf, self.nu = np.zeros(2), np.zeros(2)
        out = np.array([self.q[0], self.qd[0], self.q[1], self.qd[1]])
        uu = self.u_prev if self.delay else u
        qt = y - self.q
        eta = self.pf - (ALPHA + K_R) * qt
        e = qt + self.nu
        self.last_e = e
        chi = -(3.0 * ALPHA + K_R) * eta + (2.0 - ALPHA ** 2) * qt - self.nu
        dqd = accel(self.p, self.q, self.qd, uu) + K_S * (np.sign(e) if sgn is None else sgn) + chi
        dpf = -(K_R + 2.0 * ALPHA) * self.pf - self.nu + ((ALPHA + K_R) ** 2 + 1.0) * qt
        dnu = self.pf - ALPHA * self.nu - (ALPHA + K_R) * qt
        self.q = self.q + DT * self.qd
        self.qd = self.qd + DT * dqd
        self.pf = self.pf + DT * dpf
        self.nu = self.nu + DT * dnu
        self.u_prev = u
        return out


# ---------------------------------------------------------------------- learning and export
def learn(run_name: str) -> Tuple[np.ndarray, Dict[str, float]]:  # noqa: D401
    """E with the rig settings of run_rig_evaluation, seed 0, on one recording; its final parameters."""
    meta, runs = load_folder(DATA)
    d = as_dataset(next(r for r in runs if r.name == run_name))
    wn = float(meta["pendulum_natural_frequency_rad_s"])
    obs = make_observer("E", d, 0, gravity_scale=wn ** 2, constant_force=True, command_sign_force=True,
                        inertia_leakage=1.0, inertia_margin=0.02, change_detection=False,
                        coupling_from_pendulum=True, learn_gravity_scale=True)
    assert isinstance(obs, HybridObserver)
    obs.reset(np.array([d.meas[0, 0], 0.0, d.meas[0, 1], 0.0]))
    for k in range(len(d.t)):
        obs.update(d.meas[k], d.u[k], DT)
    return obs.theta.copy(), obs.physical_parameters()


def physical(p: np.ndarray) -> np.ndarray:
    """
    Rigid-pendulum form with the same values at the hanging position (theta = pi). Learned with the
    pendulum hanging, E cannot tell the constant and cos(theta) parts of the coupling apart: its m12 is
    right at pi but near zero upright. A rigid pendulum has m12 = ml cos(theta), constant m11 and m22,
    and potential mgl cos(theta); this form keeps every value at pi and is right near upright too.
    """
    q = np.array(p, dtype=np.float64)
    m11, ml, J, mgl = q[0] - q[1], -(q[3] - q[4]), q[6] - q[7], q[9]
    q[0:11] = [m11, 0, 0, 0, ml, 0, J, 0, 0, mgl, 0.0]
    return q


def check_against_repo(p: np.ndarray, n: int = 2000) -> float:
    """Largest difference between accel() and LinearELModel.acceleration on random states."""
    m = LinearELModel(harmonics=1, constant_force=True, command_sign_force=True)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(n):
        q = np.array([rng.uniform(-0.3, 0.3), rng.uniform(0, 2 * np.pi)])
        qd = rng.normal(0, [0.3, 3.0])
        u = float(rng.normal(0, 3.0))
        a_ref = m.acceleration(p, q, qd, np.array([u]))[0]
        worst = max(worst, float(np.abs(accel(p, q, qd, u) - a_ref).max() / (np.abs(a_ref).max() + 1e-9)))
    return worst


def export(run_name: str) -> None:
    p_learned, phys = learn(run_name)
    p = physical(p_learned)
    err = check_against_repo(p)
    names = ["W11_1", "W11_cos", "W11_sin", "W12_1", "W12_cos", "W12_sin", "W22_1", "W22_cos", "W22_sin",
             "w_cos", "w_sin", "dv_x", "dv_th", "dc_x", "dc_th", "f0", "k_u"]
    PARAMS_JSON.write_text(json.dumps({"learned_on": run_name, "p": p.tolist(), "p_as_learned": p_learned.tolist(),
                                       "form": "rigid-pendulum (physical), identical to the learned model at theta = pi",
                                       "names": names,
                                       "physical": phys, "model_check_rel_err": err}, indent=1))
    lines = [f"% Frozen Approach-E model parameters, learned by E (rig settings, seed 0) on {run_name}, in the",
             "% rigid-pendulum form: identical to the learned model at the hanging position, and right near upright",
             "% (m12 = ml cos(theta)). Use for hanging and balancing alike.",
             "% Written by scripts/rig/frozen_observer.py --export. Order: see frozen_observer.py.",
             f"% Rigid-pendulum values: M+m {p[0]:.4g} kg, ml {p[4]:.4g} kg m, I+ml^2 {p[6]:.4g} kg m^2, mgl {p[9]:.4g} N m,",
             f"%   cart viscous {p[11]:.4g} N s/m, Coulomb {p[13]:.4g} N, constant force {p[15]:.4g} N, drive compensation {p[16]:.4g} N",
             "p_obs = [ ..."]
    lines += [f"  {v:+.12e} ; ... % {nm}" for v, nm in zip(p, names)]
    lines += ["];"]
    PARAMS_M.write_text("\n".join(lines) + "\n")
    print(f"learned on {run_name}; model check against LinearELModel: max relative error {err:.2e}")
    print("physical:", {k: round(v, 4) for k, v in phys.items()})
    print(f"wrote {PARAMS_JSON.name} and {PARAMS_M.name}")


# ---------------------------------------------------------------------- replay
def load_p() -> np.ndarray:
    return np.asarray(json.loads(PARAMS_JSON.read_text())["p"])


def replay_run(p: np.ndarray, d, delay: bool = True) -> np.ndarray:
    obs = FrozenObserver(p, delay)
    return np.array([obs.step(d.meas[k], float(d.u[k])) for k in range(len(d.t))])


def replay(delay: bool = True) -> None:
    p = load_p()
    meta, runs = load_folder(DATA)
    rows = []
    for r in runs:
        if r.role not in ("train", "test"):
            continue
        d = as_dataset(r)
        est = replay_run(p, d, delay)
        half = d.t >= 0.5 * d.t[-1]
        whole = d.t >= 1.0
        for lab, m in (("second half", half), ("from 1 s", whole)):
            rows.append({"run": r.name, "window": lab,
                         "th_dot RMSE [rad/s]": float(np.sqrt(np.mean((est[m, 3] - d.velocities[m, 1]) ** 2))),
                         "x_dot RMSE [m/s]": float(np.sqrt(np.mean((est[m, 1] - d.velocities[m, 0]) ** 2))),
                         "angle err [mrad]": 1e3 * float(np.sqrt(np.mean((d.meas[m, 1] - est[m, 2]) ** 2))),
                         "finite": bool(np.all(np.isfinite(est[m])))})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"replay{'_delay' if delay else ''}.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.pivot_table(index="run", columns="window", values=["th_dot RMSE [rad/s]", "x_dot RMSE [m/s]", "angle err [mrad]"]).round(4).to_string())


def reference(run_name: str, rows: int = 0) -> None:
    """Trace of the frozen observer (with the delay) in the rig's logged units, for check_obs_step.m.
    run_name: a run in data/rig, or a path to any recording CSV; rows > 0 keeps only the first rows."""
    p = load_p()
    src = Path(run_name) if run_name.endswith(".csv") else DATA / f"{run_name}.csv"
    run_name = src.stem
    raw = np.genfromtxt(src, delimiter=",", skip_header=1)[:, :4]          # exactly what Simulink sees
    if rows > 0:
        raw = raw[:rows]
    obs = FrozenObserver(p, delay=True)
    est = np.array([obs.step(np.array([row[1], 2 * np.pi - row[2]]), N_PER_V * row[3]) for row in raw])
    out = np.column_stack([raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3],
                           est[:, 0], est[:, 1], 2 * np.pi - est[:, 2], -est[:, 3]])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savetxt(OUT / f"reference_{run_name}.csv", out, delimiter=",", fmt="%.12g",
               header="time_s,cart_pos,pend_angle,command_v,x_hat,x_dot_hat,angle_hat_logged,angle_dot_hat_logged", comments="")
    print(f"wrote {OUT / f'reference_{run_name}.csv'} ({len(out)} rows)")


MATCH_TOL = 1e-6      # live vs Python, any estimate, logged units
TIE_TOL = 1e-9        # |e| below this: the sign of the sliding term is decided by round-off


def _logged(est: np.ndarray) -> np.ndarray:
    return np.array([est[0], est[1], 2 * np.pi - est[2], -est[3]])


def compare_trace(raw: np.ndarray, p: np.ndarray | None = None, u_clip: float | None = 2.5) -> Dict[str, Any]:
    """Python's observer on a live recording's inputs, against the logged live estimates (columns 4-7).

    Sign ties. The robust term k_s sign(e) is discontinuous: when a component of e is within round-off
    of zero (|e| < TIE_TOL), the live block and Python can take opposite signs. That changes the
    velocity estimate by exactly 2 k_s dt (0.4 mm/s or mrad/s; k_s dt for a sign of 0), and the two
    copies then drift apart slightly, so later near-zero steps can split again. This happens when the
    cart or pendulum sits still. compare_trace follows such a tie: when the live estimate departs from
    Python's at row k and step k-1 had a component of e below TIE_TOL, it redoes step k-1 with that sign
    reversed (or zero) and keeps the variant that reproduces the live row. Any departure not explained
    this way is a real mismatch."""
    p = load_p() if p is None else p
    live = raw[:, 4:8]
    # The logged command is taken before the DAC's +-2.5 V clip; the live observer's command input goes
    # through a Saturation of the same limits (u_clip; None: no clip). Below the limit this changes nothing.
    u_V = raw[:, 3] if u_clip is None else np.clip(raw[:, 3], -u_clip, u_clip)
    n = len(raw)
    obs = FrozenObserver(p, delay=True)
    py = np.zeros((n, 4))
    ties, first_bad = [], None
    snap_prev = e_prev = y_prev = u_prev = None
    for k in range(n):
        y = np.array([raw[k, 1], 2 * np.pi - raw[k, 2]])
        uN = N_PER_V * u_V[k]
        snap = obs.snapshot()
        o = _logged(obs.step(y, uN))
        e_k = obs.last_e
        if first_bad is None and np.abs(o - live[k]).max() > MATCH_TOL:
            after = obs.snapshot()
            fixed = False
            tied = np.abs(e_prev) < TIE_TOL if e_prev is not None else np.zeros(2, bool)
            if tied.any():
                assert snap_prev is not None and y_prev is not None and u_prev is not None and e_prev is not None
                s0 = np.sign(e_prev)
                options = [[-s0[i], 0.0] if tied[i] else [s0[i]] for i in range(2)]
                for c0 in options[0]:
                    for c1 in options[1]:
                        obs.restore(snap_prev)
                        obs.step(y_prev, u_prev, sgn=np.array([c0, c1]))
                        snap2 = obs.snapshot()
                        o2 = _logged(obs.step(y, uN))
                        if np.abs(o2 - live[k]).max() <= MATCH_TOL:
                            ties.append({"row": k, "t": float(raw[k, 0]), "e": e_prev.copy(),
                                         "jump": o - o2})
                            o, snap, e_k, fixed = o2, snap2, obs.last_e, True
                            break
                    if fixed:
                        break
            if not fixed:
                first_bad = k
                obs.restore(after)
        py[k] = o
        snap_prev, e_prev, y_prev, u_prev = snap, e_k, y, uN
    diff = np.abs(py - live)
    return {"rows": n, "max_diff": diff.max(axis=0), "ties": ties, "first_bad": first_bad,
            "max_diff_before_bad": diff[:first_bad].max(axis=0) if first_bad else diff.max(axis=0),
            "pass": first_bad is None and diff.max() <= MATCH_TOL}


def compare(csv_path: str, u_clip: float | None = 2.5) -> Dict[str, Any]:
    """A recording made with the live observer (export_run_obs.m): Python's observer on the same inputs
    against the logged live estimates. Round-off agreement means the Simulink port ran correctly;
    sign ties (see compare_trace) are reported separately and do not count as mismatches."""
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if raw.shape[1] < 8:
        raise SystemExit("The file has no observer columns (written by export_run_obs.m?).")
    r = compare_trace(raw, u_clip=u_clip)
    d = r["max_diff"]
    print(f"{csv_path}: {r['rows']} rows")
    print(f"max |live - Python|: x_hat {d[0]:.3g} m, x_dot_hat {d[1]:.3g} m/s, "
          f"angle_hat {d[2]:.3g} rad, angle_dot_hat {d[3]:.3g} rad/s")
    if r["ties"]:
        ts = ", ".join(f"{tie['t']:.3f}" for tie in r["ties"][:8]) + (" ..." if len(r["ties"]) > 8 else "")
        print(f"sign ties followed: {len(r['ties'])} (sign of an |e| < {TIE_TOL:g} went the other way live; "
              f"each worth 2 k_s dt = {2 * K_S * DT:g}), at t = {ts} s")
    if r["pass"]:
        print("PASS (round-off)" + (", plus the sign ties above" if r["ties"] else ""))
    else:
        k = r["first_bad"]
        print(f"MISMATCH from row {k} (t = {raw[k, 0]:.3f} s), not a sign tie: check the wiring, units, "
              "Unit Delay and parameter block")
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", metavar="RUN")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--no-delay", action="store_true", help="replay without the one-sample command delay")
    ap.add_argument("--reference", metavar="RUN_OR_CSV")
    ap.add_argument("--rows", type=int, default=0, help="with --reference: only the first ROWS samples")
    ap.add_argument("--compare", metavar="CSV", help="check a live-observer recording against Python")
    ap.add_argument("--u-clip", type=float, default=2.5,
                    help="with --compare: limits [V] of the Saturation on the observer's command input (default 2.5; "
                         "0 = none; run14_balance_shadow used the block's default 0.5)")
    a = ap.parse_args()
    if a.export:
        export(a.export)
    if a.replay:
        replay(not a.no_delay)
    if a.reference:
        reference(a.reference, a.rows)
    if a.compare:
        compare(a.compare, a.u_clip if a.u_clip > 0 else None)


if __name__ == "__main__":
    main()
