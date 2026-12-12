#!/usr/bin/env python3
"""
Does training on swing-up data, which reaches upright, let the observers learn a model good enough to
balance? OFFLINE REPLAYS of rig recordings and closed-loop SIMULATIONS; nothing here ran on the rig.

Data: data/rig_2026-12-03 (swingrec.mdl, the vendor's SwingHoldPendulumExtra with logging; no observer in
the loop): run17_swingup_trial1-3 (swung up from a still hang by the controller, then held), run17_swingup_fail1
(a failed catch, ended by the cart safety stop), run18_swingup_nudge (held, two finger taps).

1. Data quality of each recording: sampling, quantization, ranges, the command beyond the DAC's +-2.5 V, the
   catch (first sample with the wrapped angle within 0.2 rad of upright; the files have no zone flag, see
   metadata.txt), whether it held, the hold law fitted from the log, the finger taps (run18).
2. Training: A-E from scratch (untrained initial parameters, empty memory, own online law, the rig settings
   of run_rig_evaluation.py) over each whole recording, command clipped to +-2.5 V, as a live shadow run;
   learning paused from 1 s before to 1 s after each finger tap, with the observers' data buffers restarted
   when it resumes. For comparison: trained on data/rig/run4_twotone_trial2 (hanging only). A, B, C: seeds
   0-4; D and E start from their physics prior and do not depend on the seed (seed 0). Reported: bounded,
   drift, bound ratio, memory rank gate over time, velocity errors while learning and, frozen, on the same
   recording; D and E: the coupling m12(theta) = c0 + c1 cos theta + c2 sin theta (and m11, m22, gravity), m12
   at upright as learned against the rigid-pendulum value, and the stack's information along it.
3. Held-out prediction of the four 6 Nov held-out runs (one-step and 0.5 s NMSE), each model frozen.
4. Closed loop (simulation), as results/untrained_balance: the vendor PendStabPD controller on the
   rigid-pendulum plant at 8 and 11 N/V, from run16's recorded catch; each frozen model replayed through
   run16 up to the catch, then driving the angle D term from the catch or switched in 10 s after it. D and E
   both as learned and in rigid-pendulum form (D-phys, E-phys). Every model also MIRRORED ((x, theta, u) ->
   (-x, 2 pi - theta, -u), a symmetry of the plant): run16 is caught at internal theta = 2 pi, and the black
   boxes A and C take the angle itself as input, so the mirror gives them the other side of upright.
5. Disturbance recovery (run18's taps):
   shadow: each frozen model replayed on run18, its angle-rate error after each tap against a quiet stretch;
   closed loop (simulation): switched in at +10 s at 8 N/V, with two kicks of the recorded taps' size (steps
   of the angle rate) at +20 s and +34 s; recovered or fell.

Usage:   python experiments/run_swingup_training.py [--seeds 5] [--workers 8] [--summary-only]
         [--models E] [--freeze-at-catch E] [--out results/swingup_training_catch]
         --freeze-at-catch: those models stop learning at the catch (first sample within ZONE of upright), so
         their frozen model is the one learned up to it, not over the hold too (the two-tone run has no catch).
Outputs: results/swingup_training/{quality.csv, training.csv, heldout.csv, closed_loop.csv, taps_shadow.csv,
         taps_closed_loop.csv, summary.txt}
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import pickle
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import filtfilt, savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "rig"))
import analyze_vendor_run13 as V  # noqa: E402
from analysis_common import HI_A, HI_B, aligned, rig_observer, rms  # noqa: E402
from run_online_vs_frozen import bound_ratio, gate, physical, set_learning  # noqa: E402
from run_untrained_balance import closed_loop_job, outcome  # noqa: E402
from src.benchmark.models import make_twin, twin_metrics  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from src.observers.cl_lstm_observer import CLLbLSTMObserver  # noqa: E402
from src.observers.hybrid_observer import HybridObserver  # noqa: E402
from src.observers.pi_icl_observer import PIICLObserver  # noqa: E402
from src.rig.rig_data import RigRun, as_dataset, convert, load_folder, load_metadata  # noqa: E402

DATA = ROOT / "data" / "rig_2026-12-03"
RIG = ROOT / "data" / "rig"
TWO_TONE = "run4_twotone_trial2"
NUDGE = "run18_swingup_nudge"
OUT = ROOT / "results" / "swingup_training"
MODELS = ("A", "B", "C", "D", "E")
SEEDED = ("A", "B", "C")                  # random initialization; D and E start from their physics prior
U_CLIP = 2.5
ZONE = 0.2                                # [rad] the hold enables within this wrapped angle of upright
X_Q, A_Q = 0.078 / 1024, 2 * np.pi / 2048
G = 9.81
PAUSE = 1.0                               # [s] learning paused this long before and after each tap
TAP_SIM = (20.0, 34.0)                    # [s after the catch] the simulated taps (13.7 s apart on the rig)
TWIN_METRICS = ("one-step NMSE x_ddot", "one-step NMSE theta_ddot", "0.5 s NMSE x", "0.5 s NMSE theta")


# ---------------------------------------------------------------------- data
def recordings() -> List[str]:
    return sorted(p.stem for p in DATA.glob("*.csv"))


def read_csv(path: Path) -> Dict[str, np.ndarray]:
    header = path.open().readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    col = {c: a[:, header.index(c)] for c in ("time_s", "cart_pos", "pend_angle", "command_v")}
    return {"t": col["time_s"] - col["time_s"][0], "x": col["cart_pos"], "a": col["pend_angle"], "u": col["command_v"]}


def catch_index(a: np.ndarray) -> int | None:
    zone = np.flatnonzero(np.abs(np.angle(np.exp(1j * a))) <= ZONE)
    return int(zone[0]) if zone.size else None


def taps(name: str) -> List[Dict[str, float]]:
    """Finger taps during the hold: bursts of the angle rate above 0.35 rad/s (the hold's own motion stays below
    0.2), from catch + 3 s; onset = where the rate last left the +-0.1 rad/s band. Size: the largest change of
    the rate within 0.5 s of the onset (the step used in the simulation)."""
    r = read_csv(DATA / f"{name}.csv")
    t, a = r["t"], r["a"]
    k0 = catch_index(a)
    if k0 is None:
        return []
    rate = savgol_filter(a, 101, 3, deriv=1, delta=DT)
    out: List[Dict[str, float]] = []
    k = k0 + 3000
    while k < len(t):
        hit = np.flatnonzero(np.abs(rate[k:]) > 0.35)
        if not hit.size:
            break
        j = k + int(hit[0])
        while j > 0 and abs(rate[j]) > 0.1:
            j -= 1
        seg = rate[j:j + 500] - rate[j]
        i = int(np.argmax(np.abs(seg)))
        out.append({"onset [s]": float(t[j]), "rate step [rad/s]": float(seg[i])})
        k = j + 3000
    return out


def load_source(source: str) -> Dict[str, Any]:
    """A training recording in the internal convention (theta = pi hanging), command clipped to +-2.5 V."""
    meta = load_metadata(RIG if source == "two-tone" else DATA)
    r = read_csv(RIG / f"{TWO_TONE}.csv" if source == "two-tone" else DATA / f"{source}.csv")
    raw = np.column_stack([r["x"], r["a"], np.clip(r["u"], -U_CLIP, U_CLIP)])
    meas, u = convert(raw, meta)
    data = as_dataset(RigRun(source, "train", r["t"], meas, u, False, 0.0))
    ref = np.column_stack([savgol_filter(meas[:, j], 301, 3, deriv=1, delta=DT) for j in range(2)])
    pauses = [] if source == "two-tone" else [(tp["onset [s]"] - PAUSE, tp["onset [s]"] + PAUSE) for tp in taps(source)]
    return {"t": r["t"], "meas": meas, "u": u, "data": data, "ref": ref,
            "k_catch": None if source == "two-tone" else catch_index(r["a"]), "pauses": pauses}


def hold_fit(x: np.ndarray, w: np.ndarray, u: np.ndarray, k0: int, k1: int) -> Tuple[Dict[str, float], float]:
    """Free least-squares fit over [k0, k1) of u = -Kp_th th - Ki_th int(th) - Kd_th th_dot_f + Kp_x x + Ki_x int(x)
    + Kd_x x_dot_f + c, with the vendor's D filters and the integrators restarting at k0 (the catch)."""
    T = V.vendor_terms(x, w, k0, 1.0)
    n = k1 - k0
    cols = {"th": w[k0:k1], "int th": -T["I_th"][:n] / V.KI_TH, "th_dot_f": -T["D_th"][:n] / V.KD_TH,
            "x": x[k0:k1], "int x": -T["I_x"][:n] / V.KI_X, "x_dot_f": T["D_x"][:n] / V.KD_X, "const": np.ones(n)}
    M = np.column_stack(list(cols.values()))
    c, *_ = np.linalg.lstsq(M, u[k0:k1], rcond=None)
    res = u[k0:k1] - M @ c
    sign = {"th": -1, "int th": -1, "th_dot_f": -1, "x": 1, "int x": -1, "x_dot_f": 1, "const": 1}
    name = {"th": "Kp_th", "int th": "Ki_th", "th_dot_f": "Kd_th", "x": "Kp_x", "int x": "Ki_x", "x_dot_f": "Kd_x", "const": "offset [V]"}
    return {name[k]: float(sign[k] * v) for k, v in zip(cols, c)}, rms(res)


def quality(name: str) -> Dict[str, Any]:
    r = read_csv(DATA / f"{name}.csv")
    t, x, a, u = r["t"], r["x"], r["a"], r["u"]
    w = np.angle(np.exp(1j * a))
    dt = np.diff(t)
    zone = np.abs(w) <= ZONE
    row: Dict[str, Any] = {"recording": name, "duration [s]": float(t[-1]),
                           "dt min [ms]": 1e3 * float(dt.min()), "dt max [ms]": 1e3 * float(dt.max()),
                           "NaN": int(np.isnan(np.column_stack([x, a, u])).sum()),
                           "largest angle step [counts]": float(np.round(np.abs(np.diff(a)).max() / A_Q, 2)),
                           "angle on the encoder grid": bool(np.allclose(np.round((a - np.pi) / A_Q), (a - np.pi) / A_Q, atol=1e-3)),
                           "largest cart step [counts]": float(np.round(np.abs(np.diff(x)).max() / X_Q, 2)),
                           "cart min [m]": float(x.min()), "cart max [m]": float(x.max()),
                           "raw angle min [rad]": float(a.min()), "raw angle max [rad]": float(a.max()),
                           "command min [V]": float(u.min()), "command max [V]": float(u.max()),
                           "samples beyond +-2.5 V": int((np.abs(u) > U_CLIP).sum())}
    k0 = catch_index(a)
    if k0 is None:
        row["caught"] = False
        return row
    out = np.flatnonzero(~zone[k0:])
    k1 = k0 + int(out[0]) if out.size else len(t)
    dev = np.abs(np.angle(np.exp(1j * (a[:k0] - np.pi))))
    row.update({"caught": True, "catch time [s]": float(t[k0]), "raw angle at the catch [rad]": float(a[k0]),
                "caught on the side": "2 pi" if a[k0] > np.pi else "0",
                "angle rate at the catch [rad/s]": float(V.vendor_velocity(a)[k0]),
                "closest approach on earlier swings (to catch - 0.5 s) [rad]": float(np.min(np.abs(w[:max(k0 - 500, 1)]))),
                "first swing beyond 90 deg from hanging [s]": float(t[np.flatnonzero(dev >= np.pi / 2)[0]]),
                "held to the end": not out.size, "in the zone for [s]": float(t[k1 - 1] - t[k0]),
                "max |wrapped angle| in the zone [rad]": float(np.abs(w[k0:k1]).max()),
                "command peak at the catch [V]": float(np.abs(u[k0:k0 + 50]).max())})
    if out.size:
        row["left the zone at [s]"] = float(t[k1])
        row["end: cart at [m]"] = float(x[-1])
        row["end: wrapped angle [rad]"] = float(w[-1])
    if k1 - k0 > 6000:
        late = slice(k0 + 5000, k1)
        row.update({"hold: angle wobble std, catch + 5 s on [mrad]": 1e3 * float(w[late].std()),
                    "hold: cart std [mm]": 1e3 * float(x[late].std()),
                    "hold: command chatter >10 Hz [mV]": 1e3 * rms(filtfilt(HI_B, HI_A, u[k0:k1])[5000:])})
    gains, res = hold_fit(x, w, u, k0, k1)
    row.update({f"hold fit {k}": v for k, v in gains.items()})
    row["hold fit residual [mV]"] = 1e3 * res
    row["PendStabPD gains residual [mV]"] = 1e3 * rms(u[k0:k1] - V.vendor_terms(x, w, k0, 8.0)["u"][:k1 - k0])
    for i, tp in enumerate(taps(name), 1):
        row[f"tap {i} onset [s]"], row[f"tap {i} rate step [rad/s]"] = tp["onset [s]"], tp["rate step [rad/s]"]
        m = (t >= tp["onset [s]"]) & (t < tp["onset [s]"] + 5.0)
        row[f"tap {i}: peak |angle| [mrad]"] = 1e3 * float(np.abs(w[m]).max())
        row[f"tap {i}: peak cart [m]"] = float(np.abs(x[m]).max())
        row[f"tap {i}: peak |command| [V]"] = float(np.abs(u[m]).max())
    return row


# ---------------------------------------------------------------------- observers
def restart_stream(obs: Any) -> None:
    """Restart the data buffers the memory records from (not the memory), so no window spans a pause."""
    if isinstance(obs, PIICLObserver):
        obs.smoother = None
        obs._ybuf, obs._ubuf, obs._stream = deque(), deque(), deque()
        obs._prev_int = obs._prev_u = None
        obs._last_record = -np.inf
    if isinstance(obs, CLLbLSTMObserver):
        obs._buffer.clear()
        obs._pending = None
        obs._capture = False


def replay_frozen(blob: bytes, S: Dict[str, Any]) -> np.ndarray:
    obs = pickle.loads(blob)
    set_learning(obs, False)
    meas, u = S["meas"], S["u"]
    obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]), reset_weights=False)
    est = np.full((len(meas), 4), np.nan)
    for k in range(len(meas)):
        e = obs.update(meas[k], u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3:
            break
        est[k] = e
    return aligned(est)


def sections(S: Dict[str, Any]) -> Dict[str, np.ndarray]:
    t, k_c = S["t"], S["k_catch"]
    if k_c is None:
        return {"whole (3 s to end)": (t >= 3.0) & (t < t[-1] - 0.2)}
    return {"swing-up (3 s to catch)": (t >= 3.0) & (t < t[k_c]),
            "hold (catch + 3 s to end)": (t >= t[k_c] + 3.0) & (t < t[-1] - 0.2)}


def coupling(obs: Any) -> Dict[str, float]:
    """D, E: m11, m12, m22 = c0 + c1 cos + c2 sin; gravity potential w_cos cos + w_sin sin; m12 at upright and
    hanging; the rigid-pendulum ml (from m12 at hanging, as physical()) and from gravity (mgl / g); the stack's
    information along m12 at upright and at hanging (normalized coordinates phi = theta / s)."""
    q = obs.theta
    out: Dict[str, float] = {}
    for name, i in (("m11", 0), ("m12", 3), ("m22", 6)):
        out.update({f"{name} const": float(q[i]), f"{name} cos": float(q[i + 1]), f"{name} sin": float(q[i + 2])})
    out.update({"gravity cos (mgl)": float(q[9]), "gravity sin": float(q[10]),
                "m12 at upright, learned": float(q[3] + q[4]), "m12 at hanging, learned": float(q[3] - q[4]),
                "ml, rigid form (-m12 at hanging)": float(q[4] - q[3]), "ml from gravity (mgl / g)": float(q[9] / G)})
    st = obs.stack_A
    if len(st):
        Om = st.information_matrix()
        cols = list(obs.cols_A)
        if 3 in cols and 4 in cols:
            for lab, sgn in (("upright", 1.0), ("hanging", -1.0)):
                g = np.zeros(len(cols))
                g[cols.index(3)], g[cols.index(4)] = obs.s[3], sgn * obs.s[4]
                g /= np.linalg.norm(g)
                lam = float(g @ Om @ g)
                out[f"stack information along m12 at {lab}"] = lam
                if isinstance(obs, HybridObserver):
                    out[f"E's CL weight along m12 at {lab}"] = lam / (lam + obs.config.lambda_damp)
    out["gate threshold lambda_bar"] = float(obs.config.lambda_bar)
    return out


def heldout_rows(obs: Any, base: Dict[str, Any], tests: List[Any]) -> List[Dict[str, Any]]:
    rows = []
    twin = make_twin(obs)
    for test in tests:
        r: Dict[str, Any] = {**base, "test": test.name}
        try:
            r.update(twin_metrics(twin, as_dataset(test)))
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            r.update({k: np.nan for k in TWIN_METRICS})
        rows.append(r)
    return rows


def tap_shadow(est: np.ndarray, S: Dict[str, Any], tp: List[Dict[str, float]]) -> Dict[str, float]:
    """Angle-rate error of a frozen replay of run18: a quiet stretch of the hold, and 0-3 s after each tap."""
    t, ref = S["t"], S["ref"]
    e = est[:, 3] - ref[:, 1]
    out = {"quiet hold (catch + 3 s to tap 1 - 1 s) [mrad/s]": 1e3 * rms(e[(t >= t[S["k_catch"]] + 3.0) & (t < tp[0]["onset [s]"] - 1.0)])}
    for i, p in enumerate(tp, 1):
        m = (t >= p["onset [s]"]) & (t < p["onset [s]"] + 3.0)
        out[f"tap {i}: RMS 0-3 s [mrad/s]"] = 1e3 * rms(e[m])
        out[f"tap {i}: peak [mrad/s]"] = 1e3 * float(np.nanmax(np.abs(e[m])))
    return out


def train_job(args: Tuple[Any, ...]) -> Dict[str, Any]:
    model, source, seed = args[:3]
    freeze_at_catch = bool(args[3]) if len(args) > 3 else False
    t0 = time.time()
    S = load_source(source)
    meas, u, ref, t = S["meas"], S["u"], S["ref"], S["t"]
    N = len(t)
    obs = rig_observer(model, S["data"], load_metadata(RIG), seed=seed)
    obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]))
    theta0 = obs.theta.copy()
    est = np.full((N, 4), np.nan)
    gate_t, gate_open = [], []
    diverged, paused, frozen_at = None, False, None
    k_freeze = S["k_catch"] if freeze_at_catch else None
    for k in range(N):
        if k_freeze is not None and k == k_freeze:
            set_learning(obs, False)
            frozen_at = float(t[k])
        p = any(a <= t[k] < b for a, b in S["pauses"])
        if p != paused and frozen_at is None:
            set_learning(obs, not p)
            if not p:
                restart_stream(obs)
            paused = p
        e = obs.update(meas[k], u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3:
            diverged = float(t[k])
            break
        est[k] = e
        if k % 100 == 99:
            g = gate(obs)
            if g is not None:
                gate_t.append(t[k])
                gate_open.append(bool(g["open"]))
    row: Dict[str, Any] = {"model": model, "trained on": source, "seed": seed, "bounded": diverged is None,
                           "diverged at [s]": diverged, "learning paused [s]": "; ".join(f"{a:.2f}-{b:.2f}" for a, b in S["pauses"])}
    if freeze_at_catch:
        row["frozen at the catch [s]"] = frozen_at
    row["drift from start (rel.)"] = float(np.linalg.norm(obs.theta - theta0) / max(float(np.linalg.norm(theta0)), 1e-12))
    row["bound ratio at end"] = bound_ratio(obs)
    if gate_t:
        op = np.array(gate_open)
        row.update({"gate open (share of time)": float(op.mean()),
                    "gate first open [s]": float(gate_t[int(np.argmax(op))]) if op.any() else np.nan,
                    "gate open at end": bool(op[-1])})
        g = gate(obs)
        assert g is not None
        row.update({"memory windows at end": g["windows"], "memory lambda_min at end": g["lambda_min"]})
        if "identified" in g:
            row["E identified directions (weight > 0.5)"] = f"{g['identified']} of {g['directions']}"
    al = aligned(est)
    for lab, m in sections(S).items():
        row[f"while learning: th_dot RMSE, {lab} [mrad/s]"] = 1e3 * rms(al[m, 3] - ref[m, 1])
        row[f"while learning: x_dot RMSE, {lab} [mm/s]"] = 1e3 * rms(al[m, 1] - ref[m, 0])
    row["training data: std of cos(theta)"] = float(np.std(np.cos(meas[:, 1])))
    row["training data: time within 90 deg of upright [s]"] = float(DT * np.sum(np.cos(meas[:, 1]) > 0))
    blobs: Dict[str, bytes] = {}
    held: List[Dict[str, Any]] = []
    shadow: List[Dict[str, Any]] = []
    if diverged is None:
        _, runs = load_folder(RIG)
        tests = [r for r in runs if r.role == "test"]
        variants = [(model, obs)]
        if isinstance(obs, PIICLObserver):
            row.update(coupling(obs))
            ph = pickle.loads(pickle.dumps(obs))
            ph.theta = physical(ph.theta)
            variants.append((f"{model}-phys", ph))
        S18 = load_source(NUDGE)
        tp = taps(NUDGE)
        for name, o in variants:
            blob = pickle.dumps(o)
            blobs[name] = blob
            base = {"model": name, "trained on": source, "seed": seed}
            held += heldout_rows(o, base, tests)
            fr = replay_frozen(blob, S)
            if name == model:
                for lab, m in sections(S).items():
                    row[f"frozen after training: th_dot RMSE, {lab} [mrad/s]"] = 1e3 * rms(fr[m, 3] - ref[m, 1])
            shadow.append({**base, **tap_shadow(replay_frozen(blob, S18), S18, tp)})
    row["seconds"] = time.time() - t0
    return {"row": row, "blobs": blobs, "heldout": held, "shadow": shadow}


def vendor_tap_shadow() -> Dict[str, Any]:
    S18 = load_source(NUDGE)
    ven = -V.vendor_velocity(2 * np.pi - S18["meas"][:, 1])       # the vendor's filtered derivative, internal sign
    est = np.column_stack([np.zeros((len(ven), 3)), ven])
    return {"model": "vendor filtered derivative", "trained on": "-", "seed": 0, **tap_shadow(est, S18, taps(NUDGE))}


# ---------------------------------------------------------------------- summary
def summary(q: pd.DataFrame | None, tr: pd.DataFrame | None, ho: pd.DataFrame | None, cl: pd.DataFrame | None,
            ts: pd.DataFrame | None, tc: pd.DataFrame | None) -> str:
    out = ["Swing-up training: OFFLINE REPLAYS of rig recordings and SIMULATIONS, not live runs.", ""]
    ff = lambda v: f"{v:.4g}"  # noqa: E731
    if q is not None:
        out += ["1. DATA QUALITY", q.set_index("recording").T.to_string(float_format=ff), ""]
    if tr is not None:
        out.append("2. TRAINING (whole recording, learning from t = 0, empty memory at the start), medians over seeds")
        cols = ["drift from start (rel.)", "bound ratio at end", "gate open (share of time)", "gate first open [s]",
                "memory windows at end"] + [c for c in tr.columns if "th_dot RMSE" in c]
        g = tr.groupby(["trained on", "model"])
        t = g[[c for c in cols if c in tr]].median(numeric_only=True)
        t.insert(0, "bounded", g["bounded"].apply(lambda s: f"{int(s.sum())}/{len(s)}"))
        out += [t.to_string(float_format=ff), ""]
        cc = [c for c in tr.columns if c.startswith(("m11", "m12", "m22", "gravity", "ml", "stack", "E's", "gate threshold"))]
        de = tr[tr.model.isin(["D", "E"])].set_index(["trained on", "model"])[cc]
        out += ["   D and E: coupling and its identification", de.T.to_string(float_format=ff), ""]
        if "E identified directions (weight > 0.5)" in tr:
            out += ["   E identified directions: " + "; ".join(f"{r['trained on']}: {r['E identified directions (weight > 0.5)']}"
                                                      for _, r in tr[tr.model == "E"].iterrows()), ""]
    if ho is not None:
        out.append("3. HELD-OUT PREDICTION (4 held-out runs of 6 Nov), median over runs and seeds")
        piv = ho.groupby(["model", "trained on"])[list(TWIN_METRICS)].median()
        out += [piv.to_string(float_format=ff), ""]
    if cl is not None:
        cl = cl.copy()
        cl["outcome"] = cl.apply(outcome, axis=1)
        cl["side"] = np.where(cl["mirrored"].eq(True), "mirrored", "as recorded") if "mirrored" in cl else "as recorded"
        out.append("4. CLOSED LOOP (simulation, vendor PendStabPD, run16's catch, 60 s): balanced / runs")
        piv = cl.pivot_table(index=["model", "kind"], columns=["side", "motor [N/V]", "mode"], values="outcome",
                             aggfunc=lambda s: f"{int((s == 'balanced').sum())}/{len(s)}")
        out += [piv.to_string(), ""]
        f = cl[cl.outcome != "balanced"]
        if len(f):
            out += ["   failures: reason counts", f.groupby(["kind", "model", "reason"]).size().to_string(), ""]
        b = cl[cl.outcome == "balanced"]
        if len(b):
            cols = ["angle wobble std, last 30 s [mrad]", "cart std, last 30 s [mm]", "controller command chatter >10 Hz, last 30 s [mV]",
                    "controller command peak |u|, before the 2.5 V clip [V]", "observer rate error RMS, last 30 s [mrad/s]"]
            out += ["   balanced cases, medians",
                    b.groupby(["kind", "model", "side", "motor [N/V]", "mode"])[cols].median().to_string(float_format=ff), ""]
    if ts is not None:
        out.append("5a. TAPS, SHADOW: frozen models replayed on run18, angle-rate error (aligned), medians over seeds")
        out += [ts.groupby(["model", "trained on"]).median(numeric_only=True).drop(columns="seed").to_string(float_format=ff), ""]
    if tc is not None:
        tc = tc.copy()
        tc["outcome"] = tc.apply(outcome, axis=1)
        if "mirrored" in tc:
            tc["side"] = np.where(tc["mirrored"].eq(True), "mirrored", "as recorded")
        else:
            tc["side"] = "as recorded"
        out.append("5b. TAPS, CLOSED LOOP (simulation, 8 N/V, switched in at +10 s, kicks at +20 s and +34 s): balanced / runs")
        out += [tc.pivot_table(index=["model", "kind"], columns="side", values="outcome",
                               aggfunc=lambda s: f"{int((s == 'balanced').sum())}/{len(s)}").to_string(), ""]
        cols = [c for c in tc.columns if c.startswith("tap ") and ":" in c]
        out += [tc[tc.outcome == "balanced"].groupby(["kind", "model", "side"])[cols].median().to_string(float_format=ff), ""]
    return "\n".join(out)


# ---------------------------------------------------------------------- main
def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--freeze-at-catch", nargs="*", default=[], choices=MODELS, metavar="MODEL",
                    help="models that stop learning at the catch")
    ap.add_argument("--out", type=Path, default=OUT, help="results folder")
    a = ap.parse_args()
    OUT = a.out if a.out.is_absolute() else ROOT / a.out
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.max_rows", 400)
    recs = recordings()
    if not a.summary_only:
        pd.DataFrame([quality(n) for n in recs]).to_csv(OUT / "quality.csv", index=False)
        sources = ["two-tone"] + recs
        jobs = [(m, s, seed, m in a.freeze_at_catch) for s in sources for m in a.models
                for seed in (range(a.seeds) if m in SEEDED else [0])]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(train_job, jobs))
        print(f"training, held-out prediction and frozen replays: {len(jobs)} jobs in {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame([r["row"] for r in res]).to_csv(OUT / "training.csv", index=False)
        pd.DataFrame([h for r in res for h in r["heldout"]]).to_csv(OUT / "heldout.csv", index=False)
        pd.DataFrame([vendor_tap_shadow()] + [h for r in res for h in r["shadow"]]).to_csv(OUT / "taps_shadow.csv", index=False)
        frozen = [(name, f"trained on {r['row']['trained on']}", r["row"]["seed"], blob) for r in res for name, blob in r["blobs"].items()]
        cjobs: List[Tuple[Any, ...]] = [(n, k, s, npv, mode, b, mir) for n, k, s, b in frozen for npv in (8.0, 11.0)
                                        for mode in ("from the catch", "switched in at +10 s") for mir in (False, True)]
        kicks = tuple(zip(TAP_SIM, [tp["rate step [rad/s]"] for tp in taps(NUDGE)]))
        tjobs: List[Tuple[Any, ...]] = [(n, k, s, 8.0, "switched in at +10 s", b, mir, kicks) for n, k, s, b in frozen for mir in (False, True)]
        tjobs.append(("vendor", "vendor", 0, 8.0, "vendor derivative throughout", None, False, kicks))
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(closed_loop_job, cjobs + tjobs))
        print(f"closed loop: {len(cjobs) + len(tjobs)} simulations in {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame(rows[:len(cjobs)]).to_csv(OUT / "closed_loop.csv", index=False)
        pd.DataFrame(rows[len(cjobs):]).to_csv(OUT / "taps_closed_loop.csv", index=False)
    rd = lambda n: pd.read_csv(OUT / n) if (OUT / n).exists() else None  # noqa: E731
    text = summary(rd("quality.csv"), rd("training.csv"), rd("heldout.csv"), rd("closed_loop.csv"),
                   rd("taps_shadow.csv"), rd("taps_closed_loop.csv"))
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
