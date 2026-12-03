#!/usr/bin/env python3
"""
Can an observer balance the pendulum starting UNTRAINED? Offline replays of the rig recordings and
closed-loop SIMULATIONS; nothing here ran on the rig.

Models A-E start from their untrained initial parameters (prior or random initialization, seeds
0-4), with an empty memory, their own online learning law and the rig settings of
experiments/run_rig_evaluation.py (analysis_common.rig_observer). For comparison: the same models
frozen at their parameters trained on data/rig/run4_twotone_trial2 (as in run_online_vs_frozen.py),
E-phys (the deployed frozen E in its rigid-pendulum form), and the vendor controller's filtered
derivative du/dt -> 1e4/(s^2 + 70.7 s + 1e4).

Test 1, replay (shadow): each observer on run13_vendor_asis, run14_balance_shadow, run15_balance_obs
and run16_balance_obs (the run with the observer from the catch), command clipped to +-2.5 V.
    (a) learning on from t = 0, through the hand lift;
    (b) learning on only from the controller's switch-on (raw angle <= 0.2 rad), memory empty then.
    Scored: angle-rate and cart-velocity RMSE against the zero-phase reference over the balancing
    section (switch-on + 3 s to the end); the start-up transient after switch-on (peak |angle-rate
    error| over 2 s; settling time: when the error low-passed at 10 Hz last exceeds 0.1 rad/s within
    10 s of switch-on, counted as not settled if it still does in the last 1 s); parameter drift and
    bound ratio; memory rank gate
    (C, D, E); divergence (NaN or |estimate| > 1e3) and its time. Estimates are aligned to the
    sample they are for (analysis_common.py); the "as published" scores are kept in the CSV.

Test 2, closed loop (simulation): the vendor controller of analyze_balance_obs_run16.py on its
rigid-pendulum plant at 8 and 11 N/V, started at run16's recorded catch. Each observer is first
replayed through run16 up to the catch (learning per variant (a) or (b)), so it arrives with the state
it would have had, then drives the angle D term (-1.8 x its rate) for 60 s:
    from the catch, or
    switched in 10 s after the catch (vendor derivative before).
    Reported: balanced for 60 s or not; when and why it failed (pendulum beyond 0.6 rad, cart at the
    0.3 m safety stop, observer diverged); angle wobble and cart motion over the last 30 s; command
    peak and chatter; the observer's rate error.

Sensitivity (simulation): the one untrained case that balanced (E, variant (b), switched in at +10 s at
8 N/V) and E-phys, switched in at +5, 10, 15, 20 and 30 s after the catch, plant at 8, 9, 10 and 11 N/V.

Usage:   python experiments/run_untrained_balance.py [--part all|replay|closed-loop|sensitivity] [--seeds 5] [--workers 8]
         (about 40 min for all, 5 seeds, on 8 cores)
Outputs: results/untrained_balance/{replay.csv, closed_loop.csv, sensitivity.csv, summary.txt}
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "rig"))
import analyze_balance_obs_run16 as R16  # noqa: E402
import analyze_vendor_run13 as V  # noqa: E402
from analysis_common import rig_observer, rms, timed  # noqa: E402
from closed_loop_sim import plant_params  # noqa: E402
from frozen_observer import accel  # noqa: E402
from frozen_observer import physical as phys_form  # noqa: E402
from run_online_vs_frozen import DFilter, bound_ratio, empty_memory, gate, physical, set_learning, train  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from src.rig.rig_data import RigRun, as_dataset, convert, load_folder, load_metadata  # noqa: E402

OUT = ROOT / "results" / "untrained_balance"
RUNS = {"run13_vendor_asis": ROOT / "data" / "rig_2026-12-01",
        "run14_balance_shadow": ROOT / "data" / "rig_2026-12-02",
        "run15_balance_obs": ROOT / "data" / "rig_2026-12-02",
        "run16_balance_obs": ROOT / "data" / "rig_2026-12-02"}
MODELS = ("A", "B", "C", "D", "E")
TRAINED = ("A", "B", "C", "D", "E", "E-phys")
N_PER_V = 8.0
U_CLIP = 2.5
ENABLE_BELOW = 0.2
X_Q, A_Q = 0.078 / 1024, 2 * np.pi / 2048
T_SIM = 60.0
SWITCH_IN = 10.0
SENS_SWITCH = (5.0, 10.0, 15.0, 20.0, 30.0)   # switch-in times [s after the catch] of the sensitivity check
HI_B, HI_A = butter(4, 10.0, btype="high", fs=1000.0)
LO_B, LO_A = butter(4, 10.0, btype="low", fs=1000.0)


# ---------------------------------------------------------------------- data
def load_run(name: str) -> Dict[str, Any]:
    folder = RUNS[name]
    meta = load_metadata(folder)
    path = folder / f"{name}.csv"
    header = path.open().readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    idx = [header.index(c) for c in ("time_s", "cart_pos", "pend_angle", "command_v")]
    raw = a[:, idx[1:]].copy()
    raw[:, 2] = np.clip(raw[:, 2], -U_CLIP, U_CLIP)
    meas, u = convert(raw, meta)
    t = a[:, idx[0]] - a[0, idx[0]]
    k0 = int(np.flatnonzero(a[:, idx[2]] <= ENABLE_BELOW)[0])
    data = as_dataset(RigRun(name, "test", t, meas, u, False, 0.0))
    return {"name": name, "t": t, "meas": meas, "u": u, "k0": k0, "data": data,
            "ref": np.column_stack([savgol_filter(meas[:, j], 301, 3, deriv=1, delta=DT) for j in range(2)])}


def rig_meta() -> Dict[str, Any]:
    meta, _ = load_folder(ROOT / "data" / "rig")
    return meta


def untrained(model: str, data: Any, seed: int) -> Any:
    return rig_observer(model, data, rig_meta(), seed=seed)


# ---------------------------------------------------------------------- test 1: replay
def replay_job(args: Tuple[str, str, str, int, bytes | None]) -> Dict[str, Any]:
    """kind: 'untrained (a)', 'untrained (b)', 'trained frozen' or 'vendor'."""
    run, model, kind, seed, blob = args
    t0 = time.time()
    R = load_run(run)
    t, meas, u, k0, ref = R["t"], R["meas"], R["u"], R["k0"], R["ref"]
    N = len(t)
    bal = (t >= t[k0] + 3.0) & (t < t[-1] - 0.2)
    row: Dict[str, Any] = {"test": "replay", "run": run, "model": model, "kind": kind, "seed": seed, "switch-on [s]": float(t[k0])}
    if kind == "vendor":
        fw, fx = DFilter(), DFilter()
        w = np.array([fw.step(v) for v in meas[:, 1]])
        v = np.array([fx.step(x) for x in meas[:, 0]])
        row.update({"th_dot RMSE [mrad/s]": 1e3 * rms((w - ref[:, 1])[bal]), "x_dot RMSE [mm/s]": 1e3 * rms((v - ref[:, 0])[bal]),
                    "diverged at [s]": np.nan})
        return row
    if kind == "trained frozen":
        assert blob is not None
        obs = pickle.loads(blob)
        set_learning(obs, False)
    else:
        obs = untrained(model, R["data"], seed)
        if kind == "untrained (b)":
            set_learning(obs, False)
    obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]), reset_weights=kind != "trained frozen")
    theta0 = obs.theta.copy()
    est = np.full((N, 4), np.nan)
    blew = None
    max_bound, gates = 0.0, []
    theta_on = theta0
    k_learn = k0 if kind == "untrained (b)" else 0
    for k in range(N):
        if k == k_learn and kind == "untrained (b)":
            empty_memory(obs)
            set_learning(obs, True)
        if k == k0:
            theta_on = obs.theta.copy()
        e = obs.update(meas[k], u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3 or not np.all(np.isfinite(obs.theta)):
            blew = k
            break
        est[k] = e
        if kind != "trained frozen" and k >= k_learn and k % 20 == 0:
            max_bound = max(max_bound, bound_ratio(obs))
            if k % 100 == 0:
                g = gate(obs)
                if g is not None:
                    gates.append((t[k], g))
    row["diverged at [s]"] = float(t[blew]) if blew is not None else np.nan
    row["diverged after switch-on [s]"] = float(t[blew] - t[k0]) if blew is not None else np.nan
    for timing, e in timed(est).items():
        p = "" if timing == "aligned" else "as published: "
        err_w = e[:, 3] - ref[:, 1]
        row[p + "th_dot RMSE [mrad/s]"] = 1e3 * rms(err_w[bal])
        row[p + "x_dot RMSE [mm/s]"] = 1e3 * rms((e[:, 1] - ref[:, 0])[bal])
        if timing == "aligned":
            first = (t >= t[k0]) & (t < t[k0] + 2.0)
            row["start-up peak |th_dot err| after switch-on [rad/s]"] = float(np.nanmax(np.abs(err_w[first]))) if np.isfinite(err_w[first]).any() else np.nan
            lo = np.full(N, np.nan)                  # settling on the error low-passed at 10 Hz (zero phase):
            okw = np.flatnonzero(np.isfinite(err_w))  # single noise spikes above 0.1 rad/s are not a transient
            if okw.size > 100:
                lo[okw] = filtfilt(LO_B, LO_A, err_w[okw])
            late = np.flatnonzero((np.abs(lo) > 0.1) & (t >= t[k0]) & (t < t[k0] + 10.0))
            last_ex = float(t[late[-1]] - t[k0]) if late.size else 0.0
            row["settled within 10 s"] = last_ex < 9.0        # below 0.1 rad/s for at least the last 1 s of the window
            row["settling to 0.1 rad/s after switch-on [s]"] = last_ex if last_ex < 9.0 else np.nan
            lift = (t > 0.2) & (t < t[k0])
            row["peak |th_dot err| during the hand lift [rad/s]"] = float(np.nanmax(np.abs(err_w[lift]))) if np.isfinite(err_w[lift]).any() else np.nan
    norm0 = max(float(np.linalg.norm(theta0)), 1e-12)
    row["drift from start (rel.)"] = float(np.linalg.norm(obs.theta - theta0)) / norm0
    row["drift after switch-on (rel.)"] = float(np.linalg.norm(obs.theta - theta_on)) / max(float(np.linalg.norm(theta_on)), 1e-12)
    row["max bound ratio"] = max_bound
    if gates:
        opened = [tt for tt, g in gates if g["open"]]
        row["gate open (share)"] = len(opened) / len(gates)
        row["gate first open [s]"] = float(opened[0]) if opened else np.nan
        row["memory windows at end"] = gates[-1][1]["windows"]
    row["seconds"] = time.time() - t0
    return row


# ---------------------------------------------------------------------- test 2: closed loop
def mirror_state(s: np.ndarray) -> np.ndarray:
    return np.array([-s[0], -s[1], 2 * np.pi - s[2], -s[3]])


class Mirrored:
    """An observer run in the mirror image, (x, theta, u) -> (-x, 2 pi - theta, -u), a symmetry of the rigid
    cart-pendulum: it sees the upright on the other side of the angle (0 instead of 2 pi), and its estimates
    are mirrored back. Used for the black-box observers, whose input is the angle itself."""

    def __init__(self, obs: Any) -> None:
        self.obs = obs

    def update(self, y: np.ndarray, u: float, dt: float) -> np.ndarray:
        return mirror_state(self.obs.update(np.array([-y[0], 2 * np.pi - y[1]]), -u, dt))

    def reset(self, x0: np.ndarray, **kw: Any) -> None:
        self.obs.reset(mirror_state(x0), **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.obs, name)


def closed_loop_job(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """args = (model, kind, seed, motor N/V, mode, pickled observer or None[, mirrored]). model 'vendor' runs
    the vendor derivative alone; kind: 'untrained (a)', 'untrained (b)', 'trained frozen' (or any label for a
    frozen observer given as a blob); mode: 'from the catch' or 'switched in at +T s' (vendor derivative before T)."""
    model, kind, seed, npv, mode, blob = args[:6]
    mirrored = bool(args[6]) if len(args) > 6 else False
    kicks = tuple(args[7]) if len(args) > 7 else ()     # (time after the catch [s], step of the vendor angle rate [rad/s])
    kick_k = {int(round(tk / DT)): dw for tk, dw in kicks}
    t0 = time.time()
    t_sw = 0.0 if mode == "from the catch" else float(mode.split("+")[1].split(" ")[0]) if "+" in mode else np.inf
    R = load_run("run16_balance_obs")
    meas, u_rec, k0 = R["meas"], R["u"], R["k0"]
    z = np.asarray(R16.catch_state(RUNS["run16_balance_obs"] / "run16_balance_obs.csv")["z"], dtype=float)
    row: Dict[str, Any] = {"test": "closed loop", "model": model, "kind": kind, "seed": seed, "motor [N/V]": npv, "mode": mode}
    if mirrored:
        row["mirrored"] = True
    obs, last = None, None
    theta0 = theta_catch = np.zeros(1)
    if model != "vendor":
        if blob is not None:
            obs = pickle.loads(blob)
            set_learning(obs, False)
            if mirrored:
                obs = Mirrored(obs)
            obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]), reset_weights=False)
        else:
            obs = untrained(model, R["data"], seed)
            if kind == "untrained (b)":
                set_learning(obs, False)
            obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]))
        theta0 = obs.theta.copy()
        for k in range(k0):                       # the recorded run up to the catch
            last = obs.update(meas[k], u_rec[k], DT)
            if not np.all(np.isfinite(last)) or np.abs(last).max() > 1e3:
                row.update({"balanced 60 s": False, "failed at, from the catch [s]": 0.0, "reason": "observer diverged before the catch (replay)"})
                return row
        if kind == "untrained (b)":
            empty_memory(obs)
            set_learning(obs, True)
        theta_catch = obs.theta.copy()
    pp = phys_form(plant_params())
    N = int(T_SIM / DT)
    fth, fx = V.DFilter(V.KD_TH), V.DFilter(V.KD_X)
    i_th = i_x = 0.0
    xs, ths, us, werr = np.zeros(N), np.zeros(N), np.zeros(N), np.full(N, np.nan)

    def f(zz, uN):
        acc = accel(pp, zz[[0, 2]], zz[[1, 3]], uN)
        return np.array([zz[1], acc[0], zz[3], acc[1]])

    fail_k, reason = None, ""
    for k in range(N):
        tk = k * DT
        xm = np.round(z[0] / X_Q) * X_Q
        th_v = -np.round(z[2] / A_Q) * A_Q          # vendor raw angle, 0 upright
        d_th_v = fth.step(-th_v)
        d_x = fx.step(-xm)
        use_obs = obs is not None and tk >= t_sw
        if obs is not None:
            assert last is not None
            if not np.all(np.isfinite(last)) or np.abs(last).max() > 1e3:
                fail_k, reason = k, "observer diverged (NaN or blow-up)"
                break
            werr[k] = last[3] - z[3]                 # model-convention rate error (same size as logged)
        d_th = V.KD_TH * float(last[3]) if (use_obs and last is not None) else d_th_v   # -1.8 x logged rate = +1.8 x model rate
        u = V.KP_TH * (-th_v) + V.KI_TH * i_th + d_th - (8.0 * (-xm) + V.KI_X * i_x + d_x)
        i_th += DT * (-th_v)
        i_x += DT * (-xm)
        u_dac = float(np.clip(u, -U_CLIP, U_CLIP))
        uN = npv * u_dac
        k1 = f(z, uN); k2 = f(z + 0.5 * DT * k1, uN); k3 = f(z + 0.5 * DT * k2, uN); k4 = f(z + DT * k3, uN)
        xs[k], ths[k], us[k] = z[0], -z[2], u
        if obs is not None:
            last = obs.update(np.array([xm, 2 * np.pi - th_v]), N_PER_V * u_dac, DT)   # the observer assumes 8 N/V
        z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if k in kick_k:
            z[3] -= kick_k[k]                       # a tap: the vendor angle (-z[2]) rate steps by dw
        if not np.all(np.isfinite(z)) or abs(z[2]) > 0.6 or abs(z[0]) > 0.3:
            fail_k = k
            reason = "cart reached the 0.3 m safety stop" if np.isfinite(z[0]) and abs(z[0]) > 0.3 else "pendulum fell (beyond 0.6 rad)"
            break
    n = N if fail_k is None else fail_k + 1
    row["balanced 60 s"] = fail_k is None
    for i, (tk, dw) in enumerate(kicks, 1):
        k_t = int(round(tk / DT))
        row[f"tap {i} at [s]"], row[f"tap {i} rate step [rad/s]"] = tk, dw
        if k_t < n:
            seg = np.abs(ths[k_t:min(n, k_t + 10000)])
            row[f"tap {i}: peak |angle| [mrad]"] = 1e3 * float(seg.max())
            row[f"tap {i}: peak |x| [m]"] = float(np.abs(xs[k_t:min(n, k_t + 10000)]).max())
            back = next((j for j in range(int(np.argmax(seg)), len(seg) - 1000) if seg[j:j + 1000].max() < 0.015), None)
            row[f"tap {i}: back within 15 mrad after [s]"] = float(back * DT) if back is not None else np.nan
    row["failed at, from the catch [s]"] = float(fail_k * DT) if fail_k is not None else np.nan
    row["reason"] = reason
    if fail_k is not None:
        pre = slice(max(0, fail_k - 1000), fail_k)
        row["observer rate error, last 1 s before failure [rad/s]"] = rms(werr[pre]) if obs is not None else np.nan
    late = slice(int(30.0 / DT), n) if fail_k is None else slice(max(0, n - 1), n)
    if fail_k is None:
        row.update({"angle wobble std, last 30 s [mrad]": 1e3 * float(ths[late].std()), "cart std, last 30 s [mm]": 1e3 * float(xs[late].std()),
                    "controller command chatter >10 Hz, last 30 s [mV]": 1e3 * rms(filtfilt(HI_B, HI_A, us[:n])[late]),
                    "command step RMS, last 30 s [mV/ms]": 1e3 * rms(np.diff(us[late])),
                    "observer rate error RMS, last 30 s [mrad/s]": 1e3 * rms(werr[late]) if obs is not None else np.nan})
    row["max |angle| [mrad]"] = 1e3 * float(np.abs(ths[:n]).max())
    row["max |x| [m]"] = float(np.abs(xs[:n]).max())
    row["controller command peak |u|, before the 2.5 V clip [V]"] = float(np.abs(us[:n]).max())
    if obs is not None:
        row["drift from start (rel.)"] = float(np.linalg.norm(obs.theta - theta0)) / max(float(np.linalg.norm(theta0)), 1e-12)
        row["drift after the catch (rel.)"] = float(np.linalg.norm(obs.theta - theta_catch)) / max(float(np.linalg.norm(theta_catch)), 1e-12)
        row["max bound ratio at end"] = bound_ratio(obs.obs if isinstance(obs, Mirrored) else obs)
    row["seconds"] = time.time() - t0
    return row


# ---------------------------------------------------------------------- summaries
def outcome(r: pd.Series) -> str:
    if r.get("test") == "replay":
        return "diverged" if pd.notna(r["diverged at [s]"]) else "ok"
    if bool(r["balanced 60 s"]):
        return "balanced"
    return "diverged" if "diverged" in str(r["reason"]) else "fell"


def summary(rp: pd.DataFrame | None, cl: pd.DataFrame | None, se: pd.DataFrame | None = None) -> str:
    out = ["Untrained observers and balancing: OFFLINE REPLAYS of rig recordings and SIMULATIONS, not live runs.", ""]
    if rp is not None:
        rp = rp.copy()
        rp["outcome"] = rp.apply(outcome, axis=1)
        if "settled within 10 s" in rp:
            rp["settled within 10 s"] = rp["settled within 10 s"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
        else:
            rp["settled within 10 s"] = np.nan
        out.append("TEST 1, replay (shadow), command clipped to +-2.5 V; errors over switch-on + 3 s to the end, aligned")
        g = rp.groupby(["kind", "model"])
        t = pd.DataFrame({"runs x seeds": g.size(), "diverged": g["outcome"].apply(lambda s: int((s == "diverged").sum())),
                          "th_dot RMSE median [mrad/s]": g["th_dot RMSE [mrad/s]"].median(),
                          "th_dot RMSE max": g["th_dot RMSE [mrad/s]"].max(),
                          "x_dot RMSE median [mm/s]": g["x_dot RMSE [mm/s]"].median(),
                          "start-up peak median [rad/s]": g["start-up peak |th_dot err| after switch-on [rad/s]"].median(),
                          "settled within 10 s [share]": g["settled within 10 s"].mean(),
                          "settling median, if settled [s]": g["settling to 0.1 rad/s after switch-on [s]"].median(),
                          "drift from start median": g["drift from start (rel.)"].median(),
                          "max bound ratio": g["max bound ratio"].max()})
        out.append(t.to_string(float_format=lambda x: f"{x:.3g}"))
        d = rp[rp.outcome == "diverged"]
        if len(d):
            out += ["", "  divergences (run, model, variant, seed: time [s], after switch-on [s])"]
            for _, r in d.iterrows():
                out.append(f"    {r['run']}, {r['model']}, {r['kind']}, seed {r['seed']}: {r['diverged at [s]']:.2f} s ({r['diverged after switch-on [s]']:+.2f})")
        if "gate open (share)" in rp:
            gg = rp[rp.kind.str.startswith("untrained") & rp.model.isin(["C", "D", "E"])].groupby(["kind", "model"])
            out += ["", "  memory rank gate (share of time open after learning starts; windows at end), median",
                    pd.DataFrame({"gate open share": gg["gate open (share)"].median(), "first open [s]": gg["gate first open [s]"].median(),
                                  "windows": gg["memory windows at end"].median()}).to_string(float_format=lambda x: f"{x:.3g}")]
        per = rp[rp.kind.str.startswith("untrained")].pivot_table(index=["model", "kind"], columns="run", values="th_dot RMSE [mrad/s]", aggfunc="median")
        out += ["", "  th_dot RMSE per run, untrained, median over seeds [mrad/s]", per.to_string(float_format=lambda x: f"{x:.3g}")]
        ref = rp[rp.kind.isin(["trained frozen", "vendor"])].pivot_table(index=["model", "kind"], columns="run", values="th_dot RMSE [mrad/s]")
        out += ["", "  references: trained frozen and the vendor's filtered derivative [mrad/s]", ref.to_string(float_format=lambda x: f"{x:.3g}"), ""]
    if cl is not None:
        cl = cl.copy()
        cl["outcome"] = cl.apply(outcome, axis=1)
        out.append(f"TEST 2, closed loop (simulation, vendor controller, run16's catch), {T_SIM:.0f} s")
        g = cl.groupby(["kind", "model", "mode", "motor [N/V]"])
        t = pd.DataFrame({"n": g.size(), "balanced": g["outcome"].apply(lambda s: int((s == "balanced").sum())),
                          "fell": g["outcome"].apply(lambda s: int((s == "fell").sum())),
                          "diverged": g["outcome"].apply(lambda s: int((s == "diverged").sum())),
                          "failed at median, from the catch [s]": g["failed at, from the catch [s]"].median(),
                          "wobble median [mrad]": g["angle wobble std, last 30 s [mrad]"].median(),
                          "cart std median [mm]": g["cart std, last 30 s [mm]"].median(),
                          "peak |u| before clip, median [V]": g["controller command peak |u|, before the 2.5 V clip [V]"].median(),
                          "chatter >10 Hz median [mV]": g["controller command chatter >10 Hz, last 30 s [mV]"].median()})
        out.append(t.to_string(float_format=lambda x: f"{x:.3g}"))
        f = cl[cl.outcome != "balanced"]
        if len(f):
            out += ["", "  failures: reason counts"]
            out.append(f.groupby(["kind", "model", "reason"]).size().to_string())
        out.append("")
    if se is not None:
        se = se.copy()
        se["switch-in [s]"] = se["mode"].str.extract(r"\+([0-9.]+)")[0].astype(float)
        se["cell"] = [("balanced" if bool(r["balanced 60 s"]) else f"failed {r['failed at, from the catch [s]'] - r['switch-in [s]']:.1f} s after") for _, r in se.iterrows()]
        out += ["SENSITIVITY (simulation): switched in at +T s after the catch, plant gain; 'failed x s after' = after the switch-in",
                se.pivot_table(index=["model", "kind", "motor [N/V]"], columns="switch-in [s]", values="cell", aggfunc=lambda v: v.iloc[0]).to_string(), ""]
    return "\n".join(out)


# ---------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("all", "replay", "closed-loop", "sensitivity"), default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    if not a.summary_only:
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            trained = {m: blob for m, blob, _ in ex.map(train, MODELS)}
        e = pickle.loads(trained["E"])
        e.theta = physical(e.theta)
        trained["E-phys"] = pickle.dumps(e)
        print(f"trained the frozen comparison models in {time.time() - t0:.0f} s", flush=True)
        seeds = range(a.seeds)
        if a.part in ("all", "replay"):
            jobs: List[Any] = [(r, m, k, s, None) for r in RUNS for m in MODELS for k in ("untrained (a)", "untrained (b)") for s in seeds]
            jobs += [(r, m, "trained frozen", 0, trained[m]) for r in RUNS for m in TRAINED]
            jobs += [(r, "vendor filtered derivative", "vendor", 0, None) for r in RUNS]
            t0 = time.time()
            with ProcessPoolExecutor(a.workers) as ex:
                rows = list(ex.map(replay_job, jobs))
            print(f"test 1: {len(jobs)} replays in {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "replay.csv", index=False)
        if a.part in ("all", "closed-loop"):
            jobs = [(m, k, s, npv, mode, None) for m in MODELS for k in ("untrained (a)", "untrained (b)") for s in seeds
                    for npv in (8.0, 11.0) for mode in ("from the catch", f"switched in at +{SWITCH_IN:g} s")]
            jobs += [(m, "trained frozen", 0, npv, mode, trained[m]) for m in TRAINED for npv in (8.0, 11.0)
                     for mode in ("from the catch", f"switched in at +{SWITCH_IN:g} s")]
            jobs += [("vendor", "vendor", 0, npv, "vendor derivative throughout", None) for npv in (8.0, 11.0)]
            t0 = time.time()
            with ProcessPoolExecutor(a.workers) as ex:
                rows = list(ex.map(closed_loop_job, jobs))
            print(f"test 2: {len(jobs)} simulations in {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "closed_loop.csv", index=False)
        if a.part in ("all", "sensitivity"):
            jobs = [(m, k, 0, npv, f"switched in at +{ts:g} s", trained.get(m)) for m, k in (("E", "untrained (b)"), ("E-phys", "trained frozen"))
                    for npv in (8.0, 9.0, 10.0, 11.0) for ts in SENS_SWITCH]
            t0 = time.time()
            with ProcessPoolExecutor(a.workers) as ex:
                rows = list(ex.map(closed_loop_job, jobs))
            print(f"sensitivity: {len(jobs)} simulations in {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv", index=False)
    rp = pd.read_csv(OUT / "replay.csv") if (OUT / "replay.csv").exists() else None
    cl = pd.read_csv(OUT / "closed_loop.csv") if (OUT / "closed_loop.csv").exists() else None
    se = pd.read_csv(OUT / "sensitivity.csv") if (OUT / "sensitivity.csv").exists() else None
    text = summary(rp, cl, se)
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
