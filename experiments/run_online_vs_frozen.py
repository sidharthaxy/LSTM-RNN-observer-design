#!/usr/bin/env python3
"""
Online vs frozen, for every observer (A-E), on recorded rig data. OFFLINE REPLAYS of recordings made
on the Feedback 33-936S rig, not live runs: the observers are causal, so a replay gives what each one
would have estimated live, but nothing here was fed back to the rig.

Setup, the same for every model:
  * Training. Each model learns online on data/rig/run4_twotone_trial2 (the recording the lab's frozen
    E was learned on) with the rig settings of experiments/run_rig_evaluation.py, seed 0. Its final
    parameters are "its trained parameters".
  * E-phys. The frozen E deployed on the rig (scripts/rig/obs_step.m) is E's trained parameter vector
    in the rigid-pendulum form (m12 = ml cos(theta); identical at hanging, right upright). It is run as
    a sixth variant, because it is the one with the 2-degree angle offset seen while balancing.
  * Test run. The command is clipped to +-2.5 V (what the DAC applies). Each model starts from its
    trained parameters, with its states reset to the first sample.
      frozen: no learning at all.
      online: frozen until the learning start, then its own learning law (A gradient, B physics-informed
              blockwise, C concurrent learning, D integral CL, E blended), with its memory (C, D, E)
              emptied at that moment, so the hand lift is never learned.
    Learning start: the vendor run, when the controller enables (raw angle <= 0.2 rad, 3.932 s); the
    swing runs, the release (last quiet sample before the largest swing rate).
      online +3 s: the same, but learning starts 3 s later, when the observer has recovered from the
              hand lift (a sensitivity check: at the start itself the state estimate is still 0.5 rad
              off after the lift, and the learning laws read that state error as model error).
      online, memory kept (C, D, E): learning starts as in "online", but the memory keeps the windows
              recorded during training instead of being emptied (new windows from the test run are added
              by the stack's own rules). A, B have no memory.
  * Reference: Savitzky-Golay velocities (cubic, 0.301 s, zero phase). The observers' update() returns
    the state after its step (the estimate for the next sample); it is scored against that sample. The vendor controller's filtered
    derivative (du/dt -> 1e4/(s^2 + 70.7 s + 1e4)) is scored against the same reference for comparison.

Reported per model and run: angle-rate and cart-velocity RMSE frozen vs online; parameter drift; bound
hits; for C, D and E the memory's rank gate; NaN or divergence; the observer's angle offset.

Runs: data/rig_2026-12-01/run13_vendor_asis (vendor balancing) and, with --swing (default on), the
1 Dec swing runs run10_*_v2 and run11_largeswing_trial2.

Usage:   python experiments/run_online_vs_frozen.py [--no-swing] [--workers 8]
Outputs: results/rig_2026-12-01/online_vs_frozen/{vendor_table.csv, swing_table.csv, all_rows.csv,
         drift_traces.csv, online_vs_frozen.png}
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import copy
import pickle
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark.models import make_observer  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from src.observers.blackbox_lstm import LbLSTMObserver  # noqa: E402
from src.observers.cl_lstm_observer import CLLbLSTMObserver  # noqa: E402
from src.observers.hybrid_observer import HybridObserver  # noqa: E402
from src.observers.pi_icl_observer import PIICLObserver  # noqa: E402
from src.observers.pilstm_observer import PILSTMObserver  # noqa: E402
from src.rig.rig_data import as_dataset, calibration_from_metadata, convert, load_folder, load_metadata  # noqa: E402

TRAIN_DIR = ROOT / "data" / "rig"
TRAIN_RUN = "run4_twotone_trial2"
TEST_DIR = ROOT / "data" / "rig_2026-12-01"
OUT = ROOT / "results" / "rig_2026-12-01" / "online_vs_frozen"
TRAINED = ("A", "B", "C", "D", "E")
MODELS = ("A", "B", "C", "D", "E", "E-phys")
VENDOR = "run13_vendor_asis"
SWING = ("run10_damp_k02_dirty_v2", "run10_damp_k02_obs_v2", "run10_damp_k04_dirty_v2",
         "run10_damp_k04_obs_v2", "run11_largeswing_trial2")
U_CLIP = 2.5
ENABLE_BELOW = 0.2                    # vendor controller: active while raw angle <= 0.2 rad
MODES = ("frozen", "online", "online +3 s", "online, memory kept")
MEMORY_MODELS = ("C", "D", "E", "E-phys")
LATE = 3.0                            # [s] delay of the late learning start
FS = 1.0 / DT
B_LO, A_LO = butter(4, 10.0, btype="low", fs=FS)
B_HI, A_HI = butter(4, 10.0, btype="high", fs=FS)
PHYS_KEYS = ("M+m", "ml", "I+ml^2", "mgl", "f0", "k_u")


# ---------------------------------------------------------------------- data
def load_test(name: str) -> Dict[str, Any]:
    """A 1 Dec recording in the internal convention (theta = pi hanging, 0 upright), command clipped."""
    meta = load_metadata(TEST_DIR)
    path = TEST_DIR / f"{name}.csv"
    header = path.open().readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    idx = [header.index(c) for c in ("time_s", "cart_pos", "pend_angle", "command_v")]
    raw = a[:, idx[1:]].copy()
    raw[:, 2] = np.clip(raw[:, 2], -U_CLIP, U_CLIP)
    meas, u = convert(raw, meta)
    t = a[:, idx[0]] - a[0, idx[0]]
    ref = np.column_stack([savgol_filter(meas[:, j], 301, 3, deriv=1, delta=DT) for j in range(2)])
    if name == VENDOR:
        k_on = int(np.flatnonzero(a[:, idx[2]] <= ENABLE_BELOW)[0])
        windows = {"balancing 6-29.8 s": (t >= 6.0) & (t < 29.8), "late 20-29.8 s": (t >= 20.0) & (t < 29.8)}
    else:
        rate = savgol_filter(meas[:, 1], 101, 3, deriv=1, delta=DT)
        k_big = int(np.argmax(np.abs(rate)))
        k_on = int(np.flatnonzero(np.abs(rate[:k_big]) < 0.2)[-1])
        t_on = t[k_on]
        windows = {"from release + 1 s": (t >= t_on + 1.0) & (t < t[-1] - 0.2),
                   "last 10 s": (t >= t[-1] - 10.2) & (t < t[-1] - 0.2)}
    return {"name": name, "t": t, "meas": meas, "u": u, "ref": ref, "k_on": k_on, "windows": windows}


class DFilter:
    """The vendor controller's derivative path (gain 1): du/dt -> 1e4/(s^2 + 70.7 s + 1e4), ode1 at 1 ms."""

    def __init__(self) -> None:
        self.s = np.zeros(2)
        self.prev: float | None = None

    def step(self, e: float) -> float:
        d = 0.0 if self.prev is None else (e - self.prev) / DT
        self.prev = e
        y = self.s[0]
        self.s = self.s + DT * np.array([self.s[1], -1e4 * self.s[0] - 70.7 * self.s[1] + 1e4 * d])
        return y


def physical(p: np.ndarray) -> np.ndarray:
    """Rigid-pendulum form of E's 17 parameters (as scripts/rig/frozen_observer.physical)."""
    q = np.array(p, dtype=np.float64)
    m11, ml, J, mgl = q[0] - q[1], -(q[3] - q[4]), q[6] - q[7], q[9]
    q[0:11] = [m11, 0, 0, 0, ml, 0, J, 0, 0, mgl, 0.0]
    return q


# ---------------------------------------------------------------------- training
def train(model: str) -> Tuple[str, bytes, Dict[str, Any]]:
    meta, runs = load_folder(TRAIN_DIR)
    d = as_dataset(next(r for r in runs if r.name == TRAIN_RUN))
    wn = float(meta["pendulum_natural_frequency_rad_s"])
    cal = calibration_from_metadata(meta)
    if cal is not None:
        wn = cal["natural_frequency"]
    obs = make_observer(model, d, 0, gravity_scale=wn ** 2 if wn > 0 else None,
                        constant_force=True, command_sign_force=True, inertia_leakage=1.0,
                        inertia_margin=0.02, change_detection=False,
                        coupling_from_pendulum=True, learn_gravity_scale=True, calibration=cal)
    obs.reset(np.array([d.meas[0, 0], 0.0, d.meas[0, 1], 0.0]))
    est = np.zeros(4)
    for k in range(len(d.t)):
        est = obs.update(d.meas[k], d.u[k], DT)
    info: Dict[str, Any] = {"model": model, "finite after training": bool(np.all(np.isfinite(est)))}
    if isinstance(obs, PIICLObserver):
        info.update({k: v for k, v in obs.physical_parameters().items() if k in PHYS_KEYS})
    return model, pickle.dumps(obs), info


# ---------------------------------------------------------------------- learning switch and diagnostics
def set_learning(obs: Any, on: bool) -> None:
    obs.config.adapt = on
    if isinstance(obs, CLLbLSTMObserver):
        obs.cl_config.adapt = on
    if isinstance(obs, PIICLObserver):
        obs.config.cl_enabled = on            # no windows recorded while frozen: nothing before the start is kept


def empty_memory(obs: Any) -> None:
    """The memory (history stacks and their data stream) emptied at the learning start."""
    if isinstance(obs, CLLbLSTMObserver):
        obs._reset_cl_state()
    if isinstance(obs, PIICLObserver):
        for st in obs.stacks:
            st.clear()
        obs.smoother = None
        obs._ybuf, obs._ubuf, obs._stream = deque(), deque(), deque()
        obs._prev_int = obs._prev_u = None
        obs._last_record = -np.inf
        obs._target_key = None
        obs._phi_H, obs._mask_H = None, np.zeros(obs.p, dtype=bool)
        obs._w2_since = None
        if isinstance(obs, HybridObserver):
            obs._hkey, obs._A, obs._U = None, None, []


def reset_keeping_memory(obs: Any, x0: np.ndarray) -> None:
    """reset(x0) for a new run, keeping the history stacks recorded so far (reset() empties them)."""
    if isinstance(obs, PIICLObserver):
        A, U = copy.deepcopy(obs.stack_A), [copy.deepcopy(u.stack) for u in obs.unact]
        obs.reset(x0, reset_weights=False)
        obs.stack_A = A
        for u, st in zip(obs.unact, U):
            u.stack = st
        obs._target_key = None
        if isinstance(obs, HybridObserver):
            obs._hkey = None
    elif isinstance(obs, CLLbLSTMObserver):
        st = copy.deepcopy(obs.stack)
        obs.reset(x0, reset_weights=False)
        obs.stack = st
    else:
        obs.reset(x0, reset_weights=False)


def bound_ratio(obs: Any) -> float:
    """1.0 = on the bound of its parameter projection (A, C: ||theta|| <= W; B: per block; D, E: ||phi - phi0|| <= W)."""
    if isinstance(obs, PIICLObserver):
        return float(np.linalg.norm(obs.theta / obs.s - obs.phi0) / obs.config.w_bar)
    if isinstance(obs, PILSTMObserver):
        bn = obs.block_norms()
        return max(bn[b] / obs.adaptation.w_bars[b] for b in bn if obs.adaptation.w_bars.get(b, 0) > 0)
    return float(np.linalg.norm(obs.theta) / obs.config.w_bar)


def nonneg_at_zero(obs: Any) -> int:
    return int(np.sum((obs.theta / obs.s)[obs.nonneg] <= 0.0)) if isinstance(obs, PIICLObserver) else 0


def gate(obs: Any) -> Dict[str, Any] | None:
    """The memory's rank gate. D, E: the actuated stack has >= cl_min_windows windows with lambda_min >=
    lambda_bar (D's Newton CL acts only then; E's blend weights CL by the stack's information, so for E
    the number of identified directions, weight > 0.5, is given too). C: the point stack has full rank."""
    if isinstance(obs, PIICLObserver):
        phi_H, mask = obs.stack_estimate()
        out = {"windows": len(obs.stack_A), "lambda_min": float(obs.stack_A.lambda_min()) if len(obs.stack_A) else 0.0,
               "open": phi_H is not None, "pinned": int(mask.sum())}
        if isinstance(obs, HybridObserver):
            w = obs.information_weights().get("actuated")
            out["identified"] = int(np.sum(w > 0.5)) if w is not None else 0
            out["directions"] = int(len(w)) if w is not None else len(obs.cols_A)
        return out
    if isinstance(obs, CLLbLSTMObserver):
        n = len(obs.stack)
        return {"windows": n, "lambda_min": float(obs.lambda_min()) if n else 0.0,
                "open": n > 0 and obs.stack.rank() == obs.cl_config.hidden_dim, "pinned": obs.stack.rank() if n else 0}
    return None


def phys(obs: Any) -> Dict[str, float]:
    if isinstance(obs, PIICLObserver):
        return {k: float(v) for k, v in obs.physical_parameters().items() if k in PHYS_KEYS}
    return {}


# ---------------------------------------------------------------------- one replay
def replay(args: Tuple[str, str, str, bytes]) -> Dict[str, Any]:
    model, run, mode, blob = args
    D = load_test(run)
    t, meas, u, ref, k_on = D["t"], D["meas"], D["u"], D["ref"], D["k_on"]
    obs = pickle.loads(blob)
    set_learning(obs, False)
    x0 = np.array([meas[0, 0], 0.0, meas[0, 1], 0.0])
    if mode == "online, memory kept":
        reset_keeping_memory(obs, x0)
    else:
        obs.reset(x0, reset_weights=False)
    N = len(t)
    est = np.full((N, 4), np.nan)
    diverged = None
    theta_on = phys_on = None
    trace: List[Tuple[float, float, float]] = []
    gates: List[Dict[str, Any]] = []
    max_bound = 0.0
    zeros_on = 0
    k_learn = k_on + (round(LATE / DT) if mode == "online +3 s" else 0)
    for k in range(N):
        if k == k_on:
            theta_on, phys_on, zeros_on = obs.theta.copy(), phys(obs), nonneg_at_zero(obs)
        if k == k_learn and mode != "frozen":
            if mode != "online, memory kept":
                empty_memory(obs)
            set_learning(obs, True)
        e = obs.update(meas[k], u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3 or not np.all(np.isfinite(obs.theta)):
            diverged = float(t[k])
            break
        est[k] = e
        if k >= k_on and (k - k_on) % 20 == 0:
            assert theta_on is not None
            drift = float(np.linalg.norm(obs.theta - theta_on)) / max(float(np.linalg.norm(theta_on)), 1e-12)
            b = bound_ratio(obs)
            max_bound = max(max_bound, b)
            trace.append((float(t[k] - t[k_on]), drift, b))
            if mode != "frozen" and k >= k_learn and (k - k_on) % 100 == 0:
                g = gate(obs)
                if g is not None:
                    gates.append({"t": float(t[k] - t[k_on]), **g})
    # update() returns the state after its Euler step, i.e. the estimate for the NEXT sample: align it
    # (est[k] is then the estimate of sample k, as obs_step.m and the 30 Nov / 1 Dec analyses report it)
    est = np.vstack([np.full((1, 4), np.nan), est[:-1]])
    row: Dict[str, Any] = {"model": model, "run": run, "mode": mode, "learning from [s]": float(t[k_learn]) if mode != "frozen" else np.nan,
                           "diverged at [s]": diverged}
    for wl, m in D["windows"].items():
        m = m & np.all(np.isfinite(est), axis=1)
        if m.sum() < 100:
            continue
        err_w = est[:, 3] - ref[:, 1]
        err_v = est[:, 1] - ref[:, 0]
        ok = np.isfinite(err_w)
        lo = np.full(N, np.nan)
        idx = np.flatnonzero(ok)                         # finite block: row 0 (alignment) and any blow-up excluded
        whole = idx.size > 100 and idx[-1] - idx[0] + 1 == idx.size
        if whole:
            lo[idx] = filtfilt(B_LO, A_LO, err_w[idx])
        row[f"th_dot RMSE [mrad/s], {wl}"] = 1e3 * float(np.sqrt(np.mean(err_w[m] ** 2)))
        if whole:                                        # the split needs one contiguous finite record
            row[f"th_dot <10 Hz [mrad/s], {wl}"] = 1e3 * float(np.sqrt(np.mean(lo[m] ** 2)))
            row[f"th_dot >10 Hz [mrad/s], {wl}"] = 1e3 * float(np.sqrt(np.mean((err_w - lo)[m] ** 2)))
        row[f"x_dot RMSE [mm/s], {wl}"] = 1e3 * float(np.sqrt(np.mean(err_v[m] ** 2)))
        # angle offset in the LOGGED convention (logged = 2 pi - theta): mean of (estimate - measured)
        res_logged = -(est[:, 2] - meas[:, 1])
        row[f"angle offset [mrad], {wl}"] = 1e3 * float(np.mean(res_logged[m]))
    row["drift at end (rel.)"] = trace[-1][1] if trace else np.nan
    row["max drift (rel.)"] = max(tr[1] for tr in trace) if trace else np.nan
    row["max bound ratio"] = max_bound
    row["bound hit"] = max_bound >= 0.99
    row["nonneg params at 0, start -> end"] = f"{zeros_on} -> {nonneg_at_zero(obs)}" if isinstance(obs, PIICLObserver) else ""
    if gates:
        opened = [g for g in gates if g["open"]]
        row["gate first open [s after start]"] = opened[0]["t"] if opened else np.nan
        row["gate open (share of time)"] = len(opened) / len(gates)
        row["memory windows at end"] = gates[-1]["windows"]
        row["memory lambda_min at end"] = gates[-1]["lambda_min"]
        row["parameters pinned at end"] = gates[-1]["pinned"]
        if "identified" in gates[-1]:
            row["E identified directions at end"] = f"{gates[-1]['identified']} of {gates[-1]['directions']}"
    if phys_on:
        end = phys(obs)
        for kk in PHYS_KEYS:
            if kk in phys_on and kk in end:
                row[f"{kk} start"], row[f"{kk} end"] = phys_on[kk], end[kk]
    return {"row": row, "trace": trace}


def vendor_reference_rows(runs: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for run in runs:
        D = load_test(run)
        f_w, f_x = DFilter(), DFilter()
        w = np.array([f_w.step(v) for v in D["meas"][:, 1]])
        v = np.array([f_x.step(v) for v in D["meas"][:, 0]])
        row: Dict[str, Any] = {"model": "vendor filtered derivative", "run": run, "mode": "-"}
        for wl, m in D["windows"].items():
            row[f"th_dot RMSE [mrad/s], {wl}"] = 1e3 * float(np.sqrt(np.mean((w - D["ref"][:, 1])[m] ** 2)))
            row[f"x_dot RMSE [mm/s], {wl}"] = 1e3 * float(np.sqrt(np.mean((v - D["ref"][:, 0])[m] ** 2)))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------- verdicts, tables, figure
def verdict(fr: pd.Series, on: pd.Series, wl: str) -> str:
    if pd.notna(on["diverged at [s]"]):
        return "diverges (NaN / blow-up)"
    a, b = fr[f"th_dot RMSE [mrad/s], {wl}"], on[f"th_dot RMSE [mrad/s], {wl}"]
    va, vb = fr[f"x_dot RMSE [mm/s], {wl}"], on[f"x_dot RMSE [mm/s], {wl}"]
    if on["bound hit"] or b > 1.1 * a or vb > 1.25 * va:
        return "drifts (worse)"
    if b < 0.9 * a:
        return "helps"
    return "no change"


def paired(df: pd.DataFrame, run: str, wl: str) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        sel = df[(df.model == m) & (df.run == run)]
        if sel.empty:
            continue
        fr = sel[sel["mode"] == "frozen"].iloc[0]
        r: Dict[str, Any] = {"model": m, "run": run,
                             "th_dot RMSE frozen [mrad/s]": fr.get(f"th_dot RMSE [mrad/s], {wl}"),
                             "x_dot RMSE frozen [mm/s]": fr.get(f"x_dot RMSE [mm/s], {wl}"),
                             "angle offset frozen [mrad]": fr.get(f"angle offset [mrad], {wl}")}
        for mode in MODES[1:]:
            tag = mode
            if (sel["mode"] == mode).sum() == 0:
                continue
            on = sel[sel["mode"] == mode].iloc[0]
            r.update({f"th_dot RMSE {tag} [mrad/s]": on.get(f"th_dot RMSE [mrad/s], {wl}"),
                      f"x_dot RMSE {tag} [mm/s]": on.get(f"x_dot RMSE [mm/s], {wl}"),
                      f"angle offset {tag} [mrad]": on.get(f"angle offset [mrad], {wl}"),
                      f"drift at end, {tag}": on["drift at end (rel.)"],
                      f"max bound ratio, {tag}": on["max bound ratio"],
                      f"gate open (share), {tag}": on.get("gate open (share of time)", np.nan),
                      f"memory windows, {tag}": on.get("memory windows at end", np.nan),
                      f"diverged at [s], {tag}": on["diverged at [s]"],
                      f"verdict, {tag}": verdict(fr, on, wl)})
        rows.append(r)
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, vt: pd.DataFrame, st: pd.DataFrame, traces: pd.DataFrame, ven_ref: Dict[str, float], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "E": "#4a3aa7", "E-phys": "#9b59b6"}
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.6))
    x = np.arange(len(vt))
    w = 0.2
    for a_, (q, unit, title, refv) in zip(
            [ax[0, 0], ax[0, 1]],
            [("th_dot RMSE", "mrad/s", "Vendor balancing: angle-rate RMSE (6-29.8 s)", ven_ref["th"]),
             ("x_dot RMSE", "mm/s", "Vendor balancing: cart-velocity RMSE (6-29.8 s)", ven_ref["x"])]):
        for j, (tag, alpha, hatch) in enumerate((("frozen", 0.3, None), ("online", 1.0, None), ("online +3 s", 0.7, "//"),
                                                 ("online, memory kept", 0.7, ".."))):
            key = f"{q} {tag} [{unit}]"
            if key not in vt:
                continue
            vals = vt[key].to_numpy(dtype=float)
            dv = vt.get(f"diverged at [s], {tag}")
            bad = ~np.isfinite(vals) if tag == "frozen" or dv is None else (~np.isfinite(vals) | dv.notna().to_numpy())
            a_.bar(x + (j - 1.5) * w, np.where(bad, np.nan, vals), w, color=[col[m] for m in vt.model], alpha=alpha,
                   hatch=hatch, edgecolor="white", label=tag)
            for xi in x[bad & (tag != "frozen")]:
                if tag != "online, memory kept" or vt.model.iloc[xi] in MEMORY_MODELS:
                    a_.annotate("div.", (xi + (j - 1.5) * w, refv * 1.6), ha="center", fontsize=6.5, color="red", rotation=90)
        ylab = unit
        a_.axhline(refv, color="k", lw=0.8, ls="--", label="vendor filtered derivative")
        a_.set_yscale("log"); a_.set_xticks(x, vt.model); a_.set_title(title, fontsize=10); a_.set_ylabel(ylab)
        a_.legend(fontsize=7); a_.grid(alpha=0.3, which="both", axis="y")
    a_ = ax[0, 2]
    for m in MODELS:
        for mode, ls in (("online", "-"), ("online +3 s", "--"), ("online, memory kept", ":")):
            tr = traces[(traces.model == m) & (traces.run == VENDOR) & (traces["mode"] == mode)]
            if len(tr):
                a_.semilogy(tr.t, np.maximum(tr.drift, 1e-6), color=col[m], ls=ls, label=m if mode == "online" else None)
    a_.set_title("Vendor balancing: parameter drift ||theta - theta_0|| / ||theta_0||\n(solid online, dashed +3 s, dotted memory kept)", fontsize=9)
    a_.set_xlabel("time after the controller enables [s]"); a_.legend(fontsize=7); a_.grid(alpha=0.3, which="both")
    a_ = ax[1, 0]
    for j, (tag, alpha) in enumerate((("frozen", 0.3), ("online", 1.0), ("online +3 s", 0.7), ("online, memory kept", 0.5))):
        key = f"angle offset {tag} [mrad]"
        if key not in vt:
            continue
        vals = vt[key].to_numpy(dtype=float)
        if tag != "frozen":
            vals = np.where(vt[f"diverged at [s], {tag}"].notna().to_numpy(), np.nan, vals)
        a_.bar(x + (j - 1.5) * w, vals, w, color=[col[m] for m in vt.model], alpha=alpha, label=tag)
    a_.axhline(0, color="k", lw=0.6); a_.set_xticks(x, vt.model)
    a_.set_title("Vendor balancing: mean angle-estimate offset (logged sign)", fontsize=10); a_.set_ylabel("mrad")
    a_.legend(fontsize=7); a_.grid(alpha=0.3, axis="y")
    if len(st):
        a_ = ax[1, 1]
        runs = list(dict.fromkeys(st.run))
        for i, m in enumerate(MODELS):
            s = st[st.model == m]
            for tag, mk in (("online", "o"), ("online +3 s", "^"), ("online, memory kept", "s")):
                if f"th_dot RMSE {tag} [mrad/s]" not in s or s[f"th_dot RMSE {tag} [mrad/s]"].isna().all():
                    continue
                ratio = (s[f"th_dot RMSE {tag} [mrad/s]"] / s["th_dot RMSE frozen [mrad/s]"]).to_numpy(dtype=float)
                ratio = np.where(np.isfinite(ratio) & s[f"diverged at [s], {tag}"].isna().to_numpy(), ratio, 30.0)   # diverged: drawn at 30
                a_.scatter(np.full(len(ratio), i) + np.linspace(-0.2, 0.2, len(ratio)), ratio, color=col[m], s=18, marker=mk)
        a_.axhline(1, color="k", lw=0.6); a_.set_yscale("log"); a_.set_xticks(np.arange(len(MODELS)), MODELS)
        a_.set_title(f"1 Dec swing runs ({len(runs)}): angle-rate RMSE online / frozen\n(o online, ^ +3 s, s memory kept; 30 = diverged)", fontsize=9)
        a_.set_ylabel("ratio (< 1: online better)"); a_.grid(alpha=0.3, which="both", axis="y")
        a_ = ax[1, 2]
        for i, m in enumerate(MODELS):
            s = st[st.model == m]
            for tag, mk in (("online", "o"), ("online +3 s", "^"), ("online, memory kept", "s")):
                if f"drift at end, {tag}" not in s or s[f"drift at end, {tag}"].isna().all():
                    continue
                a_.scatter(np.full(len(s), i) + np.linspace(-0.2, 0.2, len(s)), np.maximum(s[f"drift at end, {tag}"].astype(float), 1e-6), color=col[m], s=18, marker=mk)
        a_.set_yscale("log"); a_.set_xticks(np.arange(len(MODELS)), MODELS)
        a_.set_title("1 Dec swing runs: parameter drift at end (online)", fontsize=10); a_.grid(alpha=0.3, which="both", axis="y")
    fig.text(0.01, 0.005, "Offline replays of recorded rig data (not live runs). Each model starts from its parameters trained on "
             f"{TRAIN_RUN}; online learning starts when the controller enables (vendor run) or at the release (swing runs).",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-swing", action="store_true", help="only the vendor balancing run")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved tables")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260)
    if a.plot_only:
        df = pd.read_csv(OUT / "all_rows.csv")
        ven = df[(df.model == "vendor filtered derivative") & (df.run == VENDOR)].iloc[0]
        st = pd.read_csv(OUT / "swing_table.csv") if (OUT / "swing_table.csv").exists() else pd.DataFrame()
        plot(df, pd.read_csv(OUT / "vendor_table.csv"), st, pd.read_csv(OUT / "drift_traces.csv"),
             {"th": ven["th_dot RMSE [mrad/s], balancing 6-29.8 s"], "x": ven["x_dot RMSE [mm/s], balancing 6-29.8 s"]},
             OUT / "online_vs_frozen.png")
        return
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        trained = {m: (blob, info) for m, blob, info in ex.map(train, TRAINED)}
    e = pickle.loads(trained["E"][0])
    e.theta = physical(e.theta)
    trained["E-phys"] = (pickle.dumps(e), {"model": "E-phys", **{k: v for k, v in e.physical_parameters().items() if k in PHYS_KEYS}})
    tinfo = pd.DataFrame([trained[m][1] for m in MODELS])
    tinfo.to_csv(OUT / "trained_parameters.csv", index=False)
    print(f"trained on {TRAIN_RUN} in {time.time() - t0:.0f} s\n", tinfo.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    runs = [VENDOR] + ([] if a.no_swing else list(SWING))
    jobs = [(m, r, mode, trained[m][0]) for r in runs for m in MODELS for mode in MODES
            if mode != "online, memory kept" or m in MEMORY_MODELS]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(replay, jobs))
    print(f"\n{len(jobs)} replays in {time.time() - t0:.0f} s")
    df = pd.DataFrame([r["row"] for r in res] + vendor_reference_rows(runs))
    df.to_csv(OUT / "all_rows.csv", index=False)
    traces = pd.DataFrame([{"model": r["row"]["model"], "run": r["row"]["run"], "mode": r["row"]["mode"],
                            "t": tr[0], "drift": tr[1], "bound ratio": tr[2]} for r in res for tr in r["trace"]])
    traces.to_csv(OUT / "drift_traces.csv", index=False)

    vt = paired(df, VENDOR, "balancing 6-29.8 s")
    vt_late = paired(df, VENDOR, "late 20-29.8 s")
    for tag in ("frozen",) + MODES[1:]:
        vt[f"th_dot RMSE {tag}, late 20-29.8 s"] = vt_late[f"th_dot RMSE {tag} [mrad/s]"].to_numpy()
    vt.to_csv(OUT / "vendor_table.csv", index=False)
    ven = df[(df.model == "vendor filtered derivative") & (df.run == VENDOR)].iloc[0]
    ven_ref = {"th": ven["th_dot RMSE [mrad/s], balancing 6-29.8 s"], "x": ven["x_dot RMSE [mm/s], balancing 6-29.8 s"]}
    print("\nVENDOR BALANCING (6-29.8 s)\n", vt.drop(columns=["run"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"vendor filtered derivative: th_dot {ven_ref['th']:.1f} mrad/s, x_dot {ven_ref['x']:.2f} mm/s")
    st = pd.concat([paired(df, r, "from release + 1 s") for r in runs if r != VENDOR], ignore_index=True) if len(runs) > 1 else pd.DataFrame()
    if len(st):
        st.to_csv(OUT / "swing_table.csv", index=False)
        print("\nSWING RUNS (from release + 1 s)\n", st.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        vref = df[(df.model == "vendor filtered derivative") & (df.run != VENDOR)][["run", "th_dot RMSE [mrad/s], from release + 1 s"]]
        print("vendor filtered derivative on the swing runs:\n", vref.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    gcols = [c for c in df.columns if c.startswith(("gate", "memory", "parameters pinned", "E identified", "nonneg"))]
    pcols = [c for c in df.columns if c.endswith((" start", " end")) and c.split(" ")[0] in PHYS_KEYS]
    g = df[(df["mode"] != "frozen") & df.model.isin(["C", "D", "E", "E-phys"])][["model", "run", "mode"] + gcols + pcols]
    g.to_csv(OUT / "memory_and_parameters.csv", index=False)
    print("\nMEMORY (rank gate) AND PHYSICAL PARAMETERS, online\n", g.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    plot(df, vt, st, traces, ven_ref, OUT / "online_vs_frozen.png")
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
