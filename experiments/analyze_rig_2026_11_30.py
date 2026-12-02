#!/usr/bin/env python3
"""
Evaluation of the closed-loop lab session of 30 Nov 2026 (data/rig_2026-11-30): the frozen E observer
(scripts/rig/obs_step.m) logged in shadow and used in the cart-centring and swing-damping loops,
against the dirty derivative s/(0.02 s + 1).

Read-only with respect to the data, obs_step.m and the frozen parameters. The CSVs are read directly
(not through src.rig.rig_data.load_folder, whose run-role keywords do not include "damp" or
"largeswing").

What it does
  1. Port test (--compare) of every file: Python's FrozenObserver on the logged inputs against the
     logged live estimates.
  2. Angle zero of each run. The vendor encoder block reads pi at model start wherever the pendulum
     is; the swing runs were started with the pendulum already swinging, so their hanging position is
     not pi. The hanging position is estimated as the centre of the late swing, and an OFFLINE replay
     of the same frozen observer on the offset-corrected angle shows what the observer gives with a
     correct zero (a diagnostic only: the logged estimates are what the controller used).
  3. Velocity scores against the zero-phase Savitzky-Golay reference (cubic, 0.301 s): total RMS
     error, its part below and above 10 Hz, lag (cross-correlation peak, +-200 ms) and gain (slope).
  4. Who was in control: the logged command is matched sample by sample against the controller
     u = u_exc - 1.5 x - 2.0 v_x + K_th w_th with each velocity source.
  5. Closed-loop metrics: cart travel, command chatter, swing decay (offset-corrected), against
     scripts/rig/closed_loop_sim.py run with the same metrics.
  6. Large swing, suspicious items, the 26 Nov NaN.

Usage:   python experiments/analyze_rig_2026_11_30.py
Outputs: results/rig_2026-11-30/*.csv, *.png, summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, filtfilt, savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rig"))
from closed_loop_sim import A_Q, X_Q, plant_params  # noqa: E402
from frozen_observer import DT, N_PER_V, FrozenObserver, accel, load_p  # noqa: E402

DATA = ROOT / "data" / "rig_2026-11-30"
OLD_NAN_RUN = ROOT / "data" / "rig_2026-11-26" / "run8_loop_twotone_dirty.csv"
OUT = ROOT / "results" / "rig_2026-11-30"
FS = 1000.0
SG_WIN = 301
B_LO, A_LO = butter(4, 10.0, btype="low", fs=FS)
B_HI, A_HI = butter(4, 10.0, btype="high", fs=FS)


def two_tone(t):
    return 0.35 * (2 * np.sin(1.5 * t) + 1.2 * np.cos(3 * t))


# name: (K_th, excitation, kind, note)
RUNS: Dict[str, Tuple[float, object, str]] = {
    "run8_loop_twotone_dirty_v2": (0.0, two_tone, "twotone"),
    "run8_loop_twotone_obs": (0.0, two_tone, "twotone"),
    "run9_loop_freeswing_dirty": (0.0, None, "swing"),
    "run9_loop_freeswing_obs": (0.0, None, "swing"),
    "run10_damp_k01_dirty": (0.1, None, "swing"),
    "run10_damp_k01_obs": (0.1, None, "swing"),
    "run10_damp_k02_dirty": (0.2, None, "swing"),
    "run10_damp_k02_obs": (0.2, None, "swing"),
    "run10_damp_k04_dirty": (0.4, None, "swing"),
    "run10_damp_k04_obs": (0.4, None, "swing"),
    "run11_largeswing_trial1": (0.0, None, "large"),
}


# ---------------------------------------------------------------------- helpers
def load(name: str) -> Dict[str, np.ndarray]:
    a = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1)
    return {"t": a[:, 0], "x": a[:, 1], "ang": a[:, 2], "u": a[:, 3], "est": a[:, 4:8],
            "vx_d": a[:, 8], "w_d": a[:, 9], "flag": a[:, 10], "raw": a}


def replay(x: np.ndarray, ang: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The frozen observer (as obs_step.m, Unit Delay on the command), outputs in logged units."""
    obs = FrozenObserver(load_p(), delay=True)
    e = np.array([obs.step(np.array([x[k], 2 * np.pi - ang[k]]), N_PER_V * u[k]) for k in range(len(x))])
    return np.column_stack([e[:, 0], e[:, 1], 2 * np.pi - e[:, 2], -e[:, 3]])


def extrema(t: np.ndarray, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Times and signed values of the swing's turning points (on a lightly smoothed angle)."""
    s = savgol_filter(phi, 51, 3)
    d = np.diff(s)
    idx = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1])) + 1
    # keep only real turning points (at least 0.25 s apart: the period is 1.15 s)
    keep: List[int] = []
    for i in idx:
        if not keep or t[i] - t[keep[-1]] > 0.25:
            keep.append(i)
        elif abs(s[i]) > abs(s[keep[-1]]):
            keep[-1] = i
    keep_a = np.array(keep, dtype=int)
    return t[keep_a], s[keep_a]


def hanging_centre(t: np.ndarray, dev_deg: np.ndarray, last: float = 10.0) -> Tuple[float, float]:
    """Hanging position [deg, logged deviation from pi]: mean of the late maxima and minima.
    Also returns the centre of the first full cycle, as a consistency check."""
    te, ve = extrema(t, dev_deg)
    late = te > t[-1] - last
    mid = 0.5 * (ve[late].max() + ve[late].min())             # splits the late maxima from the minima
    late_c = 0.5 * (ve[late & (ve > mid)].mean() + ve[late & (ve <= mid)].mean())
    first = ve[(te > 0.05)][:3]
    first_c = 0.25 * first[0] + 0.5 * first[1] + 0.25 * first[2] if first.size == 3 else np.nan
    return float(late_c), float(first_c)


def rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(v ** 2)))


def score(est: np.ndarray, ref: np.ndarray, m: np.ndarray, min_ref: float) -> Dict[str, float]:
    """Error of est against ref on mask m. min_ref: below this reference RMS, lag and gain are not
    meaningful and are left out."""
    err = est - ref
    lo = filtfilt(B_LO, A_LO, err)
    out = {"rms": rms(err[m]), "below10": rms(lo[m]), "above10": rms((err - lo)[m]),
           "noise": rms(filtfilt(B_HI, A_HI, est)[m]), "lag_ms": np.nan, "gain": np.nan}
    r, e = ref[m] - ref[m].mean(), est[m] - est[m].mean()
    if rms(r) < min_ref:
        return out
    lags = np.arange(-200, 201)
    n = len(r)
    cc = [np.dot(e[max(L, 0):n + min(L, 0)], r[max(-L, 0):n - max(L, 0)]) for L in lags]
    out["lag_ms"] = float(lags[int(np.argmax(cc))])          # > 0: the estimate is late
    out["gain"] = float(np.dot(e, r) / np.dot(r, r))
    return out


# ---------------------------------------------------------------------- per-run analysis
def control_source(d: Dict[str, np.ndarray], K: float, exc) -> Dict[str, object]:
    """Matches the logged command against the controller with each velocity source, in 0.5 s windows."""
    t = d["t"]
    u_exc = exc(t) if exc else np.zeros_like(t)
    r = d["u"] - u_exc + 1.5 * d["x"]                         # = -2 v_x + K w_th, if x_des = 0
    vx = {"dirty": d["vx_d"], "obs": d["est"][:, 1]}
    w = {"dirty": d["w_d"], "obs": d["est"][:, 3]}
    combos = [(c, a) for c in vx for a in w] if K else [(c, "dirty") for c in vx]
    win = 500
    nw = len(t) // win
    best, resid = [], []
    for j in range(nw):
        s = slice(j * win, (j + 1) * win)
        res = {cmb: rms(r[s] - (-2.0 * vx[cmb[0]][s] + K * w[cmb[1]][s])) for cmb in combos}
        b = min(res, key=lambda c: res[c])
        best.append(b)
        resid.append(res[b])
    # regime changes
    changes = [(0.0, best[0])]
    for j in range(1, nw):
        if best[j] != best[j - 1]:
            changes.append((j * win / FS, best[j]))
    # gain check with the chosen sources: u - u_exc = a x + b v_x + c w + d
    src_vx = np.concatenate([vx[b[0]][j * win:(j + 1) * win] for j, b in enumerate(best)])
    src_w = np.concatenate([w[b[1]][j * win:(j + 1) * win] for j, b in enumerate(best)])
    n = len(src_vx)
    A = np.column_stack([d["x"][:n], src_vx, src_w, np.ones(n)])
    coef, *_ = np.linalg.lstsq(A, (d["u"] - u_exc)[:n], rcond=None)
    desc = "; ".join(f"from {t0:.1f} s: cart {c}" + (f", angle {a}" if K else "") for t0, (c, a) in changes)
    return {"sources": desc, "max window residual [mV]": 1e3 * max(resid),
            "fit x, v_x, w, const": ", ".join(f"{v:.4g}" for v in coef),
            "best": best, "win": win}


def chatter(u: np.ndarray, m: np.ndarray) -> Tuple[float, float]:
    """Command chatter: RMS of the 10 Hz high-passed command [mV] and RMS of the sample-to-sample
    change [mV/ms] (the metric of closed_loop_sim.py)."""
    hp = filtfilt(B_HI, A_HI, u)
    du = np.diff(u)
    return 1e3 * rms(hp[m]), 1e3 * rms(du[m[1:]])


def decay(t: np.ndarray, phi: np.ndarray, t0: float = 0.2) -> Dict[str, Any]:
    """Swing decay of phi [deg, about the hanging position]."""
    te, ve = extrema(t, phi)
    sel = te > t0
    te, A = te[sel], np.abs(ve[sel])
    out: Dict[str, Any] = {"first peak [deg]": float(A[0]), "last peak [deg]": float(A[-1])}
    above = np.flatnonzero(A >= 5.0)
    t5 = float(te[above[-1] + 1]) if above.size and above[-1] + 1 < len(A) else np.nan   # from then on < 5 deg
    out["time to < 5 deg [s]"] = t5
    above12 = np.flatnonzero(A >= 12.0)
    out["time 12 -> 5 deg (measured) [s]"] = t5 - float(te[above12[-1]]) if above12.size and np.isfinite(t5) else np.nan
    # normalised: exponential rate over the common band 12 -> 4 deg
    band = (A <= 12.0) & (A >= 4.0)
    if band.sum() >= 4 and (te[band].max() - te[band].min()) > 2.0:
        sig = -np.polyfit(te[band], np.log(A[band]), 1)[0]
        out["decay rate 12-4 deg [1/s]"] = float(sig)
        out["time 12 -> 5 deg (fit) [s]"] = float(np.log(12 / 5) / sig)
    else:
        out["decay rate 12-4 deg [1/s]"] = np.nan
        out["time 12 -> 5 deg (fit) [s]"] = np.nan
    big = A >= 2.0
    out["decay rate all peaks > 2 deg [1/s]"] = float(-np.polyfit(te[big], np.log(A[big]), 1)[0]) if big.sum() >= 4 else np.nan
    out["_te"], out["_A"] = te, A
    return out


# ---------------------------------------------------------------------- closed-loop simulation, traced
def sim_trace(pp, po, source: str, k_th: float, T: float, phi0_deg: float, offset_deg: float = 0.0):
    """As closed_loop_sim.simulate, with traces; offset_deg is added to the logged angle the
    controller's velocity source sees (the angle-zero error of the swing runs)."""
    N = int(T / DT)
    z = np.array([0.0, 0.0, np.pi + np.radians(phi0_deg), 0.0])
    obs = FrozenObserver(po, delay=True)
    zx = za = None
    u_prev = 0.0
    off = np.radians(offset_deg)
    xs, phis, us = np.zeros(N), np.zeros(N), np.zeros(N)

    def f(zz, uN):
        a = accel(pp, zz[[0, 2]], zz[[1, 3]], uN)
        return np.array([zz[1], a[0], zz[3], a[1]])

    for k in range(N):
        xm = np.round(z[0] / X_Q) * X_Q
        ang_log = np.pi + np.round((np.pi - z[2]) / A_Q) * A_Q + off
        if source == "dirty":
            if zx is None:
                zx, za = xm, ang_log
            vx, wth = (xm - zx) / 0.02, (ang_log - za) / 0.02
            zx += DT * (xm - zx) / 0.02
            za += DT * (ang_log - za) / 0.02
        else:
            est = obs.step(np.array([xm, 2 * np.pi - ang_log]), N_PER_V * u_prev)
            vx, wth = est[1], -est[3]
        u = float(np.clip(-1.5 * xm - 2.0 * vx + k_th * wth, -2.5, 2.5))
        uN = N_PER_V * u
        k1 = f(z, uN); k2 = f(z + 0.5 * DT * k1, uN); k3 = f(z + 0.5 * DT * k2, uN); k4 = f(z + DT * k3, uN)
        xs[k], phis[k], us[k] = z[0], np.degrees(np.pi - z[2]), u      # phi in the logged direction
        z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        u_prev = u
    return np.arange(N) * DT, xs, phis, us


# ---------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    port, zero, vel, ctrl, centring, damping = [], [], [], [], [], []
    store: Dict[str, Dict[str, Any]] = {}

    for name, (K, exc, kind) in RUNS.items():
        d = load(name)
        t, x, ang, u = d["t"], d["x"], d["ang"], d["u"]
        dev = np.degrees(ang - np.pi)
        print(f"{name} ...", flush=True)

        # 1. port test
        py = replay(x, ang, u)
        diff = np.abs(py - d["est"]).max(axis=0)
        port.append({"run": name, "rows": len(t), "x_hat [m]": diff[0], "x_dot_hat [m/s]": diff[1],
                     "angle_hat [rad]": diff[2], "angle_dot_hat [rad/s]": diff[3],
                     "result": "PASS" if diff.max() < 1e-6 else "MISMATCH"})

        # 2. angle zero
        rate0 = np.degrees(np.polyfit(t[:30], ang[:30], 1)[0])   # swing rate over the first 30 ms
        if kind == "twotone":
            centre, first_c = 0.0, np.nan
        else:
            centre, first_c = hanging_centre(t, dev)
        zero.append({"run": name, "swing rate at start [deg/s]": rate0,
                     "hanging position (late) [deg]": centre, "(first cycle) [deg]": first_c})
        ang_c = ang - np.radians(centre)
        phi = dev - centre
        py_c = replay(x, ang_c, u) if kind != "twotone" else py

        # 3. velocity scores
        ref_v = savgol_filter(x, SG_WIN, 3, deriv=1, delta=1 / FS)
        ref_w = savgol_filter(ang, SG_WIN, 3, deriv=1, delta=1 / FS)
        edge = (t > t[0] + 0.2) & (t < t[-1] - 0.2)
        m = edge & ((t >= 25.0) if kind == "twotone" else (t >= 1.0))
        srcs = [("observer (logged)", d["est"][:, 1], d["est"][:, 3]), ("dirty", d["vx_d"], d["w_d"])]
        if kind != "twotone":
            srcs.insert(1, ("observer, zero corrected (offline)", py_c[:, 1], py_c[:, 3]))
        for lab, v_est, w_est in srcs:
            sp = score(w_est, ref_w, m, min_ref=0.05)
            sc = score(v_est, ref_v, m, min_ref=0.005)
            vel.append({"run": name, "source": lab,
                        "pend err [mrad/s]": 1e3 * sp["rms"], "pend <10Hz": 1e3 * sp["below10"],
                        "pend >10Hz": 1e3 * sp["above10"], "pend lag [ms]": sp["lag_ms"], "pend gain": sp["gain"],
                        "cart err [mm/s]": 1e3 * sc["rms"], "cart <10Hz": 1e3 * sc["below10"],
                        "cart >10Hz": 1e3 * sc["above10"], "cart lag [ms]": sc["lag_ms"], "cart gain": sc["gain"]})

        # 4. who was in control
        cs = control_source(d, K, exc)
        ctrl.append({"run": name, "K_th": K, "in control": cs["sources"],
                     "max residual [mV]": cs["max window residual [mV]"], "fitted gains": cs["fit x, v_x, w, const"]})

        # 5. closed loop
        hp_mv, step_mv = chatter(u, edge)
        if kind == "twotone":
            mm = (t >= 15.0) & edge
            hp_mv, step_mv = chatter(u, mm)
            centring.append({"run": name, "window": "15-50 s",
                             "cart peak |x| [m]": float(np.abs(x[mm]).max()), "cart min [m]": float(x[mm].min()),
                             "cart RMS [m]": rms(x[mm]), "cart max-min [m]": float(x[mm].max() - x[mm].min()),
                             "cart mean [m]": float(x[mm].mean()), "cart std [m]": float(x[mm].std()),
                             "cart min 0-8.4 s (dirty in control in both) [m]": float(x[t < 8.4].min()),
                             "u RMS [V]": rms(u[mm]),
                             "chatter HP10 [mV]": hp_mv, "chatter step [mV/ms]": step_mv})
        else:
            dc = decay(t, phi)
            row = {"run": name, "K_th": K, "hanging pos [deg]": centre}
            row.update({k: v for k, v in dc.items() if not k.startswith("_")})
            row.update({"cart travel max-min [m]": float(x.max() - x.min()), "cart peak |x| [m]": float(np.abs(x).max()),
                        "peak |u| [V]": float(np.abs(u[t > 0.5]).max()), "chatter HP10 [mV]": hp_mv,
                        "chatter step [mV/ms]": step_mv})
            damping.append(row)
            store[name] = {"t": t, "phi": phi, "te": dc["_te"], "A": dc["_A"], "centre": centre}

        store.setdefault(name, {}).update({"t": t, "x": x, "u": u, "ref_w": ref_w, "ref_v": ref_v,
                                            "w_obs": d["est"][:, 3], "w_obs_c": py_c[:, 3], "w_d": d["w_d"],
                                            "vx_obs": d["est"][:, 1], "vx_d": d["vx_d"], "phi": phi,
                                            "flag": d["flag"], "dt_max": float(np.diff(t).max()), "kind": kind,
                                            "ang_res": (d["est"][:, 2] - ang), "ang_res_c": (py_c[:, 2] - ang_c)})

    df_port, df_zero, df_vel = pd.DataFrame(port), pd.DataFrame(zero), pd.DataFrame(vel)
    df_ctrl, df_cent, df_damp = pd.DataFrame(ctrl), pd.DataFrame(centring), pd.DataFrame(damping)
    for nm, df in (("port_test", df_port), ("angle_zero", df_zero), ("velocity_scores", df_vel),
                   ("control_source", df_ctrl), ("centring", df_cent), ("damping", df_damp)):
        df.to_csv(OUT / f"{nm}.csv", index=False)
    fmt = lambda v: f"{v:.4g}"  # noqa: E731
    print("\n1. Port test\n", df_port.to_string(index=False, float_format=lambda v: f"{v:.2g}"))
    print("\n2. Angle zero\n", df_zero.to_string(index=False, float_format=fmt))
    print("\n3. Velocity scores\n", df_vel.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("\n4. Control source\n", df_ctrl.to_string(index=False, float_format=fmt))
    print("\n5a. Centring\n", df_cent.to_string(index=False, float_format=fmt))
    print("\n5b. Damping\n", df_damp.to_string(index=False, float_format=fmt))

    # ---- simulation with the same metrics
    print("\nsimulating ...", flush=True)
    pp, po = plant_params(), load_p()
    sim_rows = []
    offs = {0.1: -1.5, 0.2: 8.6, 0.4: -20.4}
    for _, r in df_zero.iterrows():
        if r["run"].startswith("run10") and r["run"].endswith("_obs"):
            offs[{"k01": 0.1, "k02": 0.2, "k04": 0.4}[r["run"].split("_")[2]]] = r["hanging position (late) [deg]"]
    cases = [(s, k, 0.0) for k in (0.0, 0.1, 0.2, 0.4) for s in ("dirty", "observer")]
    cases += [("observer", k, offs[k]) for k in (0.1, 0.2, 0.4)]
    for s, k, off in cases:
        ts, xs, phis, us = sim_trace(pp, po, s, k, 40.0, 17.0, off)
        dc = decay(ts, phis, t0=0.0)
        m = ts > 0.2
        hp_mv, step_mv = chatter(us, m)
        sim_rows.append({"source": s, "K_th": k, "angle zero error [deg]": off,
                         "decay rate 12-4 deg [1/s]": dc["decay rate 12-4 deg [1/s]"],
                         "time 12 -> 5 deg (fit) [s]": dc["time 12 -> 5 deg (fit) [s]"],
                         "decay rate all peaks > 2 deg [1/s]": dc["decay rate all peaks > 2 deg [1/s]"],
                         "time to < 5 deg [s]": dc["time to < 5 deg [s]"],
                         "cart travel max-min [m]": float(xs.max() - xs.min()), "peak |u| [V]": float(np.abs(us[m]).max()),
                         "chatter HP10 [mV]": hp_mv, "chatter step [mV/ms]": step_mv})
    df_sim = pd.DataFrame(sim_rows)
    df_sim.to_csv(OUT / "damping_sim.csv", index=False)
    print("\n5c. Simulation, released from 17 deg, same metrics\n", df_sim.to_string(index=False, float_format=fmt))

    # ---- 6. large swing: error by amplitude
    L = store["run11_largeswing_trial1"]
    te, A = L["te"], L["A"]
    env = np.interp(L["t"], te, A)
    rows = []
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 80)):
        m = (env >= lo) & (env < hi) & (L["t"] > 1.0) & (L["t"] < L["t"][-1] - 0.2)
        if m.sum() < 500:
            continue
        rows.append({"swing amplitude [deg]": f"{lo}-{hi}", "seconds": m.sum() / FS,
                     "observer logged [mrad/s]": 1e3 * rms((L["w_obs"] - L["ref_w"])[m]),
                     "observer zero-corrected [mrad/s]": 1e3 * rms((L["w_obs_c"] - L["ref_w"])[m]),
                     "dirty [mrad/s]": 1e3 * rms((L["w_d"] - L["ref_w"])[m]),
                     "reference RMS [rad/s]": rms(L["ref_w"][m]),
                     "angle residual logged [mrad]": 1e3 * rms(L["ang_res"][m]),
                     "angle residual corrected [mrad]": 1e3 * rms(L["ang_res_c"][m])})
    df_large = pd.DataFrame(rows)
    df_large.to_csv(OUT / "large_swing_by_amplitude.csv", index=False)
    print("\n6. Large swing by amplitude\n", df_large.to_string(index=False, float_format=fmt))

    # ---- 7. suspicious items
    sus = []
    for name, s in store.items():
        t = s["t"]
        first = (t > 0.0) & (t < 0.5)
        e_start = np.abs(s["w_obs"] - s["ref_w"])
        settle = t[np.flatnonzero(e_start > 0.1)].max() if np.any((e_start > 0.1) & (t < 5)) else 0.0
        sus.append({"run": name, "largest time step [ms]": 1e3 * s["dt_max"],
                    "min x [m]": float(s["x"].min()), "max x [m]": float(s["x"].max()),
                    "samples |x| > 0.28 m": int((np.abs(s["x"]) > 0.28).sum()),
                    "obs_flag nonzero": int((s["flag"] != 0).sum()),
                    "start: obs pend err 0-0.5 s [rad/s]": float(e_start[first].max()),
                    "start: last time pend err > 0.1 rad/s within 5 s [s]": float(min(settle, 5.0)),
                    "start: |u| max 0-0.5 s [V]": float(np.abs(s["u"][first]).max())})
    df_sus = pd.DataFrame(sus)
    df_sus.to_csv(OUT / "suspicious.csv", index=False)
    print("\n7. Suspicious items\n", df_sus.to_string(index=False, float_format=fmt))

    # ---- 8. 26 Nov NaN: arguments of the three library tanh calls around the failing sample
    raw = np.loadtxt(OLD_NAN_RUN, delimiter=",", skiprows=1)
    nan_row = int(np.flatnonzero(~np.isfinite(raw[:, 4:8]).all(axis=1))[0])
    py_old = replay(raw[: nan_row + 1, 1], raw[: nan_row + 1, 2], raw[: nan_row + 1, 3])
    u_prev = np.concatenate([[0.0], raw[:nan_row, 3]])
    args = pd.DataFrame({"row": np.arange(nan_row - 4, nan_row + 1),
                         "command term 8u/0.05": 8 * u_prev[nan_row - 4:nan_row + 1] / 0.05,
                         "cart friction x_dot_hat/0.01": py_old[nan_row - 4:nan_row + 1, 1] / 0.01,
                         "pend friction theta_dot_hat/0.05": -py_old[nan_row - 4:nan_row + 1, 3] / 0.05})
    print(f"\n8. 26 Nov run: first NaN at row {nan_row}; arguments of the library tanh calls (Python replay)\n",
          args.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    # how often did the 30 Nov runs exercise the command term in the same range?
    n_tot = n_rng = n_above = 0
    for name in RUNS:
        u = load(name)["u"]
        z = np.abs(8 * u / 0.05)
        n_tot += len(z); n_rng += int(((z >= 44) & (z < 64)).sum()); n_above += int((z >= 64).sum())
    print(f"30 Nov: {n_tot} samples; command-term argument in [44, 64): {n_rng}; >= 64: {n_above}; flag 8 never set")
    args.to_csv(OUT / "nan_26nov_tanh_arguments.csv", index=False)
    with open(OUT / "nan_counts.txt", "w") as fh:
        fh.write(f"first NaN row 26 Nov: {nan_row}\n30 Nov samples {n_tot}, |8u/0.05| in [44,64): {n_rng}, >= 64: {n_above}\n")

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for name, s in store.items():
        if "te" not in s or name.startswith("run11"):
            continue
        style = "-" if name.endswith("_obs") else "--"
        K = RUNS[name][0]
        col = {0.0: "0.4", 0.1: "C0", 0.2: "C1", 0.4: "C3"}[K]
        ax[0].semilogy(s["te"], s["A"], style, color=col, marker=".", ms=3, lw=1,
                       label=f"K {K}, {'observer' if name.endswith('_obs') else 'dirty'}")
    ax[0].axhline(5, color="k", lw=0.5)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("swing peak about hanging [deg]")
    ax[0].set_title("Swing decay on the rig (solid: observer in control)"); ax[0].legend(fontsize=7, ncol=2)
    ax[0].grid(alpha=0.3, which="both")
    for name in ("run8_loop_twotone_dirty_v2", "run8_loop_twotone_obs"):
        s = store[name]
        m = (s["t"] > 30) & (s["t"] < 34)
        ax[1].plot(s["t"][m], s["u"][m], lw=0.7, label=name.replace("run8_loop_twotone_", ""))
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("command [V]")
    ax[1].set_title("Two-tone centring loop: command, 30-34 s"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "closed_loop.png", dpi=120); plt.close()

    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    m = (L["t"] > 0.5) & (L["t"] < 8)
    ax[0].plot(L["t"][m], L["ref_w"][m], "k", lw=1, label="reference")
    ax[0].plot(L["t"][m], L["w_obs"][m], lw=0.8, label="observer, logged (angle zero 45 deg off)")
    ax[0].plot(L["t"][m], L["w_obs_c"][m], lw=0.8, label="observer, zero corrected (offline)")
    ax[0].plot(L["t"][m], L["w_d"][m], lw=0.5, alpha=0.6, label="dirty")
    ax[0].set_ylabel("pendulum rate [rad/s]"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    ax[1].plot(L["t"][m], L["phi"][m], lw=0.8); ax[1].set_ylabel("angle about hanging [deg]")
    ax[1].set_xlabel("time [s]"); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "large_swing.png", dpi=120); plt.close()
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
