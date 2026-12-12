#!/usr/bin/env python3
"""
Stage A, step 1a: confirm the structure of SwingHoldPendulumExtra's hold controller (simulink/swingrec.mdl)
by rebuilding the logged command of the swing-up recordings offline, with the gains read from the model and
no fitting:

    u = -25 th - 0.2 int(th) - 1.5 th_dot_f + 7 x + 0.5 int(x) + 4 x_dot_f

th = wrapped angle (0 upright, on the 0 or the 2 pi side), x = cart position; each D path is
gain -> du/dt -> 1e4 / (s^2 + 70.7 s + 1e4) as Simulink runs it (ode1, 1 ms; the Derivative block outputs 0
at its first step); integrators (forward Euler) and D filters restart each time the hold enables, i.e. each
time the wrapped angle enters the zone |th| <= 0.2 rad. Only samples inside the zone are compared (outside it
the swing-up law drives the cart).

Usage: python stage_a/hold_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from analyze_vendor_run13 import DFilter  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402

DATA = ROOT / "data" / "rig_2026-12-03"
ZONE = 0.2
HOLD = {"kp_th": 25.0, "ki_th": 0.2, "kd_th": 1.5, "kp_x": 7.0, "ki_x": 0.5, "kd_x": 4.0}
PENDSTAB = {"kp_th": 25.0, "ki_th": 0.1, "kd_th": 1.8, "kp_x": 8.0, "ki_x": 0.3, "kd_x": 4.0}


class HoldController:
    """The vendor's hold / balancing PID (one enable): gains as in HOLD or PENDSTAB, restarted at construction."""

    def __init__(self, g: Dict[str, float]) -> None:
        self.g = g
        self.fth, self.fx = DFilter(g["kd_th"]), DFilter(g["kd_x"])
        self.i_th = self.i_x = 0.0

    def step(self, th: float, x: float, th_dot_logged: float | None = None) -> float:
        """Command [V] for wrapped angle th (0 upright) and cart x; with th_dot_logged given, the angle D term is
        -kd_th * th_dot_logged (the observer's rate) instead of the vendor's filtered derivative (whose filter
        keeps running, as the copied D path in the Simulink model does)."""
        g = self.g
        d_th = self.fth.step(-th)
        if th_dot_logged is not None:
            d_th = -g["kd_th"] * th_dot_logged
        d_x = self.fx.step(-x)
        u = g["kp_th"] * (-th) + g["ki_th"] * self.i_th + d_th - (g["kp_x"] * (-x) + g["ki_x"] * self.i_x + d_x)
        self.i_th += DT * (-th)
        self.i_x += DT * (-x)
        return u


def rebuild(name: str, gains: Dict[str, float] = HOLD) -> Dict[str, float]:
    a = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1)
    x, ang, u = a[:, 1], a[:, 2], a[:, 3]
    w = np.angle(np.exp(1j * ang))
    zone = np.abs(w) <= ZONE
    err: List[float] = []
    segments = 0
    ctrl = None
    for k in range(len(x)):
        if not zone[k]:
            ctrl = None
            continue
        if ctrl is None:                       # the hold enables: integrators and D filters restart
            ctrl = HoldController(gains)
            segments += 1
        err.append(ctrl.step(w[k], x[k]) - u[k])
    e = np.abs(np.array(err))
    return {"recording": name, "hold segments": segments, "hold samples": int(zone.sum()),
            "max |error| [V]": float(e.max()), "RMS error [V]": float(np.sqrt(np.mean(e ** 2))),
            "max |logged command| in the hold [V]": float(np.abs(u[zone]).max())}


def main() -> None:
    names = sorted(p.stem for p in DATA.glob("run1[78]_*.csv"))
    print("Hold controller of SwingHoldPendulumExtra, gains -25 -0.2 -1.5 / +7 +0.5 +4, rebuilt from the log (no fit):")
    worst = 0.0
    for n in names:
        r = rebuild(n)
        worst = max(worst, r["max |error| [V]"])
        p = rebuild(n, PENDSTAB)
        print(f"  {n:24s} segments {r['hold segments']:2d}, samples {r['hold samples']:6d}: max |error| {r['max |error| [V]']:.2e} V, "
              f"RMS {r['RMS error [V]']:.2e} V (command up to {r['max |logged command| in the hold [V]']:.2f} V); "
              f"with PendStabPD's gains instead: max {p['max |error| [V]']:.3f} V")
    print(f"largest error over all recordings: {worst:.2e} V")


if __name__ == "__main__":
    main()
