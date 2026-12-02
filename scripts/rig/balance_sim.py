#!/usr/bin/env python3
"""
Upright balancing rehearsal: does an LQR balancing loop work when its velocities come from the
frozen E observer (obs_step.m), against the dirty derivative and the true velocities?

The frozen model was learned with the pendulum hanging, where the constant and cos(theta) parts of
the coupling m12 cannot be told apart: it has m12(pi) = -0.106 (right) but m12(0) = +0.003 (wrong;
a rigid pendulum has m12 = ml cos(theta), so +0.106 upright). physical() rebuilds the model in the
rigid-pendulum form from the same values at hanging: m12 = ml cos(theta) with ml = -m12(pi),
constant m11 and m22, potential mgl cos(theta). It is identical at the hanging position.
(frozen_observer.physical; frozen_e_params.m holds this form.)

Plant: physical() of E's parameters learned on run5_fading_trial1 (a different recording from the
observer's run4_twotone_trial2). Encoder steps, +-2.5 V clip, 8 N/V, RK4 at 1 kHz, 1 ms observer
command delay. Controller: continuous LQR on the upright linearization of the observer's model,
u [V] = -K [x, x_dot, phi, phi_dot], phi = theta (0 upright), applied with the chosen velocity source.

Usage:   python scripts/rig/balance_sim.py
Outputs: results/frozen_observer/balance_*.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_continuous_are

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frozen_observer import DT, N_PER_V, FrozenObserver, accel, load_p, physical  # noqa: E402
from closed_loop_sim import OUT, plant_params  # noqa: E402


X_Q, A_Q = 0.078 / 1024, 2 * np.pi / 2048
NAMES = ["W11_1", "W11_cos", "W11_sin", "W12_1", "W12_cos", "W12_sin", "W22_1", "W22_cos", "W22_sin",
         "w_cos", "w_sin", "dv_x", "dv_th", "dc_x", "dc_th", "f0", "k_u"]


def lqr_gain(p: np.ndarray, Q=(30.0, 1.0, 300.0, 3.0), R=1.0) -> np.ndarray:
    """K [V per (m, m/s, rad, rad/s)] for the upright linearization; u_N = N_PER_V u_V."""
    m11, ml, J, mgl, b = p[0], p[4], p[6], p[9], p[11]
    M = np.array([[m11, ml], [ml, J]])          # cos(0) = 1
    Mi = np.linalg.inv(M)
    # M q_ddot = [u_N - b x_dot, mgl phi]  (potential mgl cos(phi): -dP/dphi = mgl sin(phi))
    A = np.zeros((4, 4))
    A[0, 1] = A[2, 3] = 1.0
    A[[1, 3], 1] = Mi @ np.array([-b, 0.0])
    A[[1, 3], 2] = Mi @ np.array([0.0, mgl])
    B = np.zeros((4, 1))
    B[[1, 3], 0] = Mi @ np.array([N_PER_V, 0.0])
    P = solve_continuous_are(A, B, np.diag(Q), np.array([[R]]))
    return (B.T @ P / R).ravel()


def simulate(pp, po, K, source: str, T: float = 20.0, phi0: float = 0.10):
    N = int(T / DT)
    z = np.array([0.0, 0.0, phi0, 0.0])          # model convention, theta = phi (upright 0)
    obs = FrozenObserver(po, delay=True) if po is not None else None
    zx = za = None
    u_prev = 0.0
    phis, xs, us = np.zeros(N), np.zeros(N), np.zeros(N)

    def f(zz, uN):
        a = accel(pp, zz[[0, 2]], zz[[1, 3]], uN)
        return np.array([zz[1], a[0], zz[3], a[1]])

    for k in range(N):
        xm = np.round(z[0] / X_Q) * X_Q
        thm = np.round(z[2] / A_Q) * A_Q
        if source == "true":
            vx, vth = z[1], z[3]
        elif source == "dirty":
            if zx is None:
                zx, za = xm, thm
            vx, vth = (xm - zx) / 0.02, (thm - za) / 0.02
            zx += DT * (xm - zx) / 0.02
            za += DT * (thm - za) / 0.02
        else:
            assert obs is not None
            est = obs.step(np.array([xm, thm]), N_PER_V * u_prev)
            vx, vth = est[1], est[3]
        u = float(np.clip(-(K @ np.array([xm, vx, thm, vth])), -2.5, 2.5))
        uN = N_PER_V * u
        k1 = f(z, uN); k2 = f(z + 0.5 * DT * k1, uN); k3 = f(z + 0.5 * DT * k2, uN); k4 = f(z + DT * k3, uN)
        phis[k], xs[k], us[k] = z[2], z[0], u
        z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        u_prev = u
        if abs(z[2]) > 0.6 or abs(z[0]) > 0.45 or not np.all(np.isfinite(z)):
            return {"source": source, "balanced": False, "failed at [s]": round(k * DT, 2),
                    "max |phi| [deg]": float(np.degrees(np.abs(phis[:k + 1]).max())), "max |x| [m]": float(np.abs(xs[:k + 1]).max())}
    late = slice(N // 2, N)
    return {"source": source, "balanced": True, "failed at [s]": np.nan,
            "max |phi| [deg]": float(np.degrees(np.abs(phis).max())),
            "phi RMS 2nd half [deg]": float(np.degrees(np.sqrt(np.mean(phis[late] ** 2)))),
            "max |x| [m]": float(np.abs(xs).max()),
            "u RMS [V]": float(np.sqrt(np.mean(us ** 2))),
            "u step RMS [mV/ms]": 1e3 * float(np.sqrt(np.mean(np.diff(us) ** 2)))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.parse_args()
    po = load_p()                                   # the rigid-pendulum form (frozen_observer.py --export)
    po_raw = np.asarray(json.loads((HERE / "frozen_e_params.json").read_text())["p_as_learned"])
    pp = physical(plant_params())
    K = lqr_gain(po)
    print("LQR gain K [V per m, m/s, rad, rad/s] (model convention, phi = theta, 0 upright):", np.round(K, 3))
    rows = []
    for phi0 in (0.05, 0.10, 0.20):
        for src, obs_p in (("true", None), ("dirty", None), ("observer, physical model", po), ("observer, frozen as learned", po_raw)):
            r = simulate(pp, obs_p, K, "observer" if obs_p is not None else src, 20.0, phi0)
            r["source"], r["start [deg]"] = src, round(float(np.degrees(phi0)), 1)
            rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "balance_sim.csv", index=False)
    (OUT / "balance_lqr_gain.json").write_text(json.dumps({"K_model_convention": K.tolist()}))


if __name__ == "__main__":
    main()
