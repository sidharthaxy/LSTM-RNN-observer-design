#!/usr/bin/env python3
"""
Closed-loop rehearsal for the lab session of 26 Nov 2026: the frozen E observer (obs_step.m) feeding
the cart-centring loop and a swing-damping loop, against the dirty derivative the rig uses now.

Plant: E's model learned on a DIFFERENT recording (run5_fading_trial1) than the observer's
(run4_twotone_trial2), so plant and observer do not match exactly. Encoder steps on both signals
(0.078/1024 m, 2 pi/2048 rad), command clipped to +-2.5 V, 8 N/V, RK4 at 1 kHz.

Controllers (u in V, x in m, theta_dot in the LOGGED convention, which is what Simulink sees):
    centring loop      u = u_exc - 1.5 x - 2.0 v_x
    + swing damping    u = ... + K_th * w_th
where v_x, w_th come either from the dirty derivative s/(0.02 s + 1) (the rig's present loop) or
from the frozen observer. The test cases:
    1. centring only, two-tone u_exc = 0.35 (2 sin 1.5t + 1.2 cos 3t) V, 50 s;
    2. swing damping, pendulum released from 25 deg, no excitation, 30 s, K_th swept.

Usage:   python scripts/rig/closed_loop_sim.py
Outputs: results/frozen_observer/closed_loop_*.csv, printed tables
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from frozen_observer import DT, N_PER_V, FrozenObserver, accel, learn, load_p  # noqa: E402

OUT = HERE.parents[1] / "results" / "frozen_observer"
X_Q, A_Q = 0.078 / 1024, 2 * np.pi / 2048
PLANT_RUN = "run5_fading_trial1"


def plant_params() -> np.ndarray:
    f = OUT / f"plant_{PLANT_RUN}.json"
    if f.exists():
        return np.asarray(json.loads(f.read_text())["p"])
    p, _ = learn(PLANT_RUN)
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"p": p.tolist()}))
    return p


def simulate(pp: np.ndarray, po: np.ndarray, source: str, k_th: float, u_exc, T: float, phi0_deg: float) -> Dict[str, Any]:
    """One closed-loop run. source: 'dirty' or 'observer'. k_th in V per (rad/s, logged convention)."""
    N = int(T / DT)
    z = np.array([0.0, 0.0, np.pi + np.radians(phi0_deg), 0.0])   # [x, x_dot, theta, theta_dot], model convention
    obs = FrozenObserver(po, delay=True)
    zx = za = None
    u_prev = 0.0
    xs, ths, us, vx_err, vth_err = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)

    def f(zz, uN):
        a = accel(pp, zz[[0, 2]], zz[[1, 3]], uN)
        return np.array([zz[1], a[0], zz[3], a[1]])

    for k in range(N):
        t = k * DT
        xm = np.round(z[0] / X_Q) * X_Q
        ang_log = np.pi + np.round((np.pi - z[2]) / A_Q) * A_Q         # logged angle = 2 pi - theta, quantized
        if source == "dirty":
            if zx is None:
                zx, za = xm, ang_log
            vx, wth = (xm - zx) / 0.02, (ang_log - za) / 0.02
            zx += DT * (xm - zx) / 0.02
            za += DT * (ang_log - za) / 0.02
        else:
            est = obs.step(np.array([xm, 2 * np.pi - ang_log]), N_PER_V * u_prev)
            vx, wth = est[1], -est[3]
        u = float(np.clip(u_exc(t) - 1.5 * xm - 2.0 * vx + k_th * wth, -2.5, 2.5))
        uN = N_PER_V * u
        k1 = f(z, uN); k2 = f(z + 0.5 * DT * k1, uN); k3 = f(z + 0.5 * DT * k2, uN); k4 = f(z + DT * k3, uN)
        xs[k], ths[k], us[k] = z[0], z[2] - np.pi, u
        vx_err[k], vth_err[k] = vx - z[1], wth - (-z[3])
        z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        u_prev = u
        if not np.all(np.isfinite(z)) or abs(z[0]) > 0.45:
            return {"source": source, "K_th": k_th, "unstable or end stop at [s]": round(t, 2)}
    t = np.arange(N) * DT
    amp = pd.Series(np.abs(ths)).rolling(int(1.2 / DT), min_periods=1).max().to_numpy()   # swing envelope
    below5 = np.flatnonzero(amp < np.radians(5.0))
    du = np.diff(us)
    late = t >= T / 2
    return {
        "source": source, "K_th": k_th,
        "max |x| [m]": float(np.abs(xs).max()),
        "time to swing < 5 deg [s]": float(t[below5[0]]) if below5.size else np.nan,
        "u RMS [V]": float(np.sqrt(np.mean(us ** 2))),
        "u step RMS [mV/ms] (chatter)": 1e3 * float(np.sqrt(np.mean(du ** 2))),
        "v_x error RMS [mm/s], 2nd half": 1e3 * float(np.sqrt(np.mean(vx_err[late] ** 2))),
        "theta_dot error RMS [mrad/s], 2nd half": 1e3 * float(np.sqrt(np.mean(vth_err[late] ** 2))),
    }


def main() -> None:
    po, pp = load_p(), plant_params()
    pd.set_option("display.width", 220)
    two_tone = lambda t: 0.35 * (2 * np.sin(1.5 * t) + 1.2 * np.cos(3 * t))
    zero = lambda t: 0.0
    rows = [simulate(pp, po, s, 0.0, two_tone, 50.0, 0.0) for s in ("dirty", "observer")]
    df1 = pd.DataFrame(rows)
    print("1. Centring loop only, two-tone 0.35 V, 50 s")
    print(df1.drop(columns=["time to swing < 5 deg [s]"], errors="ignore").to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    rows = []
    for s in ("dirty", "observer"):
        for k in (0.0, -0.05, -0.1, -0.2, -0.4, -0.8, 0.05, 0.1, 0.2, 0.4):
            rows.append(simulate(pp, po, s, k, zero, 30.0, 25.0))
    df2 = pd.DataFrame(rows)
    print("\n2. Swing damping, released from 25 deg, no excitation, 30 s (K_th in V per rad/s, logged convention)")
    print(df2.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    OUT.mkdir(parents=True, exist_ok=True)
    df1.to_csv(OUT / "closed_loop_centring.csv", index=False)
    df2.to_csv(OUT / "closed_loop_damping.csv", index=False)


if __name__ == "__main__":
    main()
