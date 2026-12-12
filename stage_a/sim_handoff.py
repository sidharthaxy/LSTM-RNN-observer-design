#!/usr/bin/env python3
"""
Stage A, step 1: simulate handing the hold controller's angle D term over to the frozen E observer in the
swing-up model (SwingHoldPendulumExtra, simulink/swingrec.mdl). SIMULATION ONLY; nothing here ran on the rig.

Observer: E (rig settings, gain_norm="inertia") trained on run17_swingup_trial1, 2 or 3 and frozen at the
catch (stage_a/train_export.train), as learned and in the rigid-pendulum form (E-phys), run as the explicit
frozen observer of scripts/rig/obs_step.m (frozen_observer.FrozenObserver, one-sample command delay; it
matches the frozen HybridObserver to ~1e-14).

Plant: the rigid-pendulum plant of scripts/rig/closed_loop_sim.py (E learned on run5_fading_trial1, rigid
form), RK4 at 1 ms, encoder quantization, command clipped to +-2.5 V, motor gain 8 or 11 N/V (the observer
always assumes 8). Start: the recorded catch of each swing-up recording (run17 trials 1-3, fail1, run18):
plant state at the catch from the log (Savitzky-Golay rates); the observer has run through the recording up to
the catch, as the live block would (it runs from model start).

Controller: the hold controller of SwingHoldPendulumExtra, u = -25 th - 0.2 int th - 1.5 th_dot_f + 7 x
+ 0.5 int x + 4 x_dot_f (confirmed by stage_a/hold_check.py), restarted at the catch; with the observer, its
angle D term is -1.5 x (observer's logged angle rate), from the catch or switched in 10 s after it (the
vendor's D path before). For comparison the same simulation with PendStabPD's gains (-25 -0.1 -1.8 / +8 +0.3
+4) and with the vendor's own D path throughout. Optional: two taps, angle-rate steps of run18's recorded taps
(-0.52 and +1.56 rad/s) at 20 and 34 s after the catch.

Balanced: 60 s without leaving the stabilisation zone (wrapped angle within 0.2 rad: beyond it the hold
disengages and the swing-up law takes over) or reaching the cart stop (0.4 m in swingrec, 0.3 m in PendStabPD).
While balanced, over the last 30 s: angle wobble std, cart std, command chatter above 10 Hz.

Usage: python stage_a/sim_handoff.py [--workers 8]     (writes results/stage_a/handoff.csv, not committed)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import filtfilt, savgol_filter

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for _p in (HERE, ROOT, ROOT / "experiments", ROOT / "scripts" / "rig"):
    sys.path.insert(0, str(_p))

from analysis_common import HI_A, HI_B, rms  # noqa: E402
from closed_loop_sim import plant_params  # noqa: E402
from frozen_observer import FrozenObserver, accel, physical  # noqa: E402
from hold_check import HOLD, PENDSTAB, HoldController  # noqa: E402
from run_swingup_training import catch_index, taps  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402

DATA = ROOT / "data" / "rig_2026-12-03"
OUT = ROOT / "results" / "stage_a"
TRAIN = ("run17_swingup_trial1", "run17_swingup_trial2", "run17_swingup_trial3")
CATCHES = TRAIN + ("run17_swingup_fail1", "run18_swingup_nudge")
X_Q, A_Q = 0.078 / 1024, 2 * np.pi / 2048
N_PER_V, U_CLIP, ZONE = 8.0, 2.5, 0.2
T_SIM, SWITCH_IN, TAP_T = 60.0, 10.0, (20.0, 34.0)
CART_STOP = {"hold": 0.4, "pendstab": 0.3}
GAINS = {"hold": HOLD, "pendstab": PENDSTAB}


def catch(name: str) -> Dict[str, Any]:
    a = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1)
    x, ang, u = a[:, 1], a[:, 2], np.clip(a[:, 3], -U_CLIP, U_CLIP)
    k0 = catch_index(ang)
    v = savgol_filter(x, 101, 3, deriv=1, delta=DT)
    w = savgol_filter(ang, 101, 3, deriv=1, delta=DT)
    return {"name": name, "x": x[:k0], "ang": ang[:k0], "u": u[:k0], "k0": k0,
            "z": np.array([x[k0], v[k0], 2 * np.pi - ang[k0], -w[k0]])}     # [x, x_dot, theta, theta_dot] model convention


def train_job(name: str) -> Tuple[str, np.ndarray, np.ndarray]:
    from train_export import train
    obs, _ = train(name)
    return name, obs.theta.copy(), physical(obs.theta)


def sim_job(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """(model label, p or None, trained on, catch name, controller, N/V, mode, taps on)."""
    label, p, trained_on, cname, ctrl_name, npv, mode, tapped = args
    C = catch(cname)
    pp = physical(plant_params())
    obs = None
    if p is not None:                               # the observer has run through the recording up to the catch
        obs = FrozenObserver(p, delay=True)
        for k in range(C["k0"]):
            obs.step(np.array([C["x"][k], 2 * np.pi - C["ang"][k]]), N_PER_V * C["u"][k])
    t_sw = 0.0 if mode == "from the catch" else (SWITCH_IN if obs is not None else np.inf)
    kicks = {}
    if tapped:
        steps = [tp["rate step [rad/s]"] for tp in taps("run18_swingup_nudge")]
        kicks = {int(round(tk / DT)): dw for tk, dw in zip(TAP_T, steps)}
    ctrl = HoldController(GAINS[ctrl_name])
    z = C["z"].copy()
    N = int(T_SIM / DT)
    ws, xs, us, werr = np.zeros(N), np.zeros(N), np.zeros(N), np.full(N, np.nan)

    def f(zz: np.ndarray, uN: float) -> np.ndarray:
        acc = accel(pp, zz[[0, 2]], zz[[1, 3]], uN)
        return np.array([zz[1], acc[0], zz[3], acc[1]])

    fail_k, reason = None, ""
    for k in range(N):
        xm = np.round(z[0] / X_Q) * X_Q
        a_m = np.pi + np.round((2 * np.pi - z[2] - np.pi) / A_Q) * A_Q      # logged angle, on the encoder grid
        w = float(np.angle(np.exp(1j * a_m)))                              # wrapped, 0 upright
        rate = None
        if obs is not None:
            est_rate_logged = -float(obs.qd[1])                            # the block's est 4 (before its update)
            werr[k] = est_rate_logged - (-z[3])
            if not np.isfinite(est_rate_logged) or abs(est_rate_logged) > 1e3:
                fail_k, reason = k, "observer diverged"
                break
            if k * DT >= t_sw:
                rate = est_rate_logged
        u = ctrl.step(w, xm, rate)
        u_dac = float(np.clip(u, -U_CLIP, U_CLIP))
        if obs is not None:
            obs.step(np.array([xm, 2 * np.pi - a_m]), N_PER_V * u_dac)     # obs_step with the delayed command
        uN = npv * u_dac
        k1 = f(z, uN); k2 = f(z + 0.5 * DT * k1, uN); k3 = f(z + 0.5 * DT * k2, uN); k4 = f(z + DT * k3, uN)
        ws[k], xs[k], us[k] = w, z[0], u
        z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if k in kicks:
            z[3] -= kicks[k]                                               # the logged angle rate steps by dw
        w_next = float(np.angle(np.exp(1j * (2 * np.pi - z[2]))))
        if not np.all(np.isfinite(z)):
            fail_k, reason = k, "plant state not finite"
            break
        if abs(w_next) > ZONE:
            fail_k, reason = k, "left the zone (hold disengages)"
            break
        if abs(z[0]) > CART_STOP[ctrl_name]:
            fail_k, reason = k, f"cart reached the {CART_STOP[ctrl_name]} m stop"
            break
    n = N if fail_k is None else fail_k + 1
    row: Dict[str, Any] = {"model": label, "trained on": trained_on, "catch": cname, "controller": ctrl_name,
                           "motor [N/V]": npv, "mode": mode, "taps": tapped, "balanced 60 s": fail_k is None,
                           "failed at, from the catch [s]": np.nan if fail_k is None else fail_k * DT, "reason": reason,
                           "max |angle| [mrad]": 1e3 * float(np.abs(ws[:n]).max()), "max |x| [m]": float(np.abs(xs[:n]).max())}
    if fail_k is None:
        late = slice(int(30.0 / DT), N)
        row.update({"angle wobble std, last 30 s [mrad]": 1e3 * float(ws[late].std()),
                    "cart std, last 30 s [mm]": 1e3 * float(xs[late].std()),
                    "command chatter >10 Hz, last 30 s [mV]": 1e3 * rms(filtfilt(HI_B, HI_A, us)[late]),
                    "observer rate error RMS, last 30 s [mrad/s]": 1e3 * rms(werr[late]) if obs is not None else np.nan})
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        trained = {n: (pl, pp) for n, pl, pp in ex.map(train_job, TRAIN)}
    jobs: List[Tuple[Any, ...]] = []
    for ctrl in ("hold", "pendstab"):
        for cname in CATCHES:
            for npv in (8.0, 11.0):
                for tapped in (False, True):
                    jobs.append(("vendor", None, "", cname, ctrl, npv, "vendor derivative throughout", tapped))
                    for tr, (pl, pphys) in trained.items():
                        for label, p in (("E", pl), ("E-phys", pphys)):
                            for mode in ("from the catch", f"switched in at +{SWITCH_IN:g} s"):
                                jobs.append((label, p, tr, cname, ctrl, npv, mode, tapped))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(sim_job, jobs, chunksize=4))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "handoff.csv", index=False)
    pd.set_option("display.width", 250)
    g = df.groupby(["controller", "model", "motor [N/V]", "taps"])["balanced 60 s"].agg(lambda s: f"{int(s.sum())}/{len(s)}")
    print(g.unstack(["motor [N/V]", "taps"]).to_string())
    print(f"\n{len(df)} simulations -> {OUT / 'handoff.csv'}")


if __name__ == "__main__":
    main()
