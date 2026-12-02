#!/usr/bin/env python3
"""
The vendor's balancing controller (PendStabPD, as supplied) on the rig, 1 Dec 2026
(data/rig_2026-12-01/run13_vendor_asis.csv), and what happens if the frozen E observer replaces its
filtered derivatives.

  1. Data quality; the controller's enable time (raw angle <= 0.2 rad).
  2. Reconstruction of the vendor controller from the logged x and angle, matched sample by sample
     against the logged command; a free least-squares fit of the gains; the terms at switch-on.
  3. The vendor's filtered velocities (gain -> du/dt -> 1e4/(s^2 + 70.7 s + 1e4), forward Euler as
     ode1) rebuilt offline, and the frozen observer replayed in shadow on the same run, with the
     command as logged (before the DAC clip) and clipped to +-2.5 V. Both against a zero-phase
     Savitzky-Golay reference (0.301 s and 0.101 s windows) and against each other.
  4. A closed-loop simulation of the vendor controller on the rigid-pendulum plant of
     scripts/rig/balance_sim.py, with the vendor derivative, or the observer, in the angle D path (and
     in both D paths), from a catch at 0.2 rad and with a mid-run switch.

Correction (2 Dec 2026): the "observer from the catch" cases here start the observer with the logged
angle and rate errors but zero auxiliary filter states, which is not the state the live observer has at
the catch, and wrongly predict a runaway; run16 caught on the observer. The corrected simulation, from
the observer's full replayed state, is in experiments/analyze_balance_obs_run16.py.

Usage:   python experiments/analyze_vendor_run13.py
Outputs: results/rig_2026-12-01/vendor/*.csv, *.png; printed tables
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
from scipy.signal import savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "rig"))
import analyze_rig_2026_11_30 as A  # noqa: E402
from closed_loop_sim import plant_params  # noqa: E402
from frozen_observer import DT, N_PER_V, FrozenObserver, accel, load_p, physical  # noqa: E402

CSV = ROOT / "data" / "rig_2026-12-01" / "run13_vendor_asis.csv"
OUT = ROOT / "results" / "rig_2026-12-01" / "vendor"
X_Q, A_Q = 0.078 / 1024, 2 * np.pi / 2048
WN2, TWO_ZW = 1e4, 70.7                     # D filter 1e4 / (s^2 + 70.7 s + 1e4)
# gains as read from the model by the user; KP_X is checked against the log below
KP_TH, KI_TH, KD_TH = 25.0, 0.1, 1.8
KP_X_READ, KI_X, KD_X = 3.0, 0.3, 4.0
ENABLE_BELOW = 0.2


class DFilter:
    """gain -> du/dt -> 1e4/(s^2 + 70.7 s + 1e4), as Simulink with ode1 at 1 ms: the Derivative block
    outputs 0 at its first step (no stale memory: the log shows no kick), the filter's output is its
    state before the Euler update."""

    def __init__(self, gain: float) -> None:
        self.g, self.s = gain, np.zeros(2)
        self.prev: float | None = None

    def step(self, e: float) -> float:
        d = 0.0 if self.prev is None else self.g * (e - self.prev) / DT
        self.prev = e
        y = self.s[0]
        self.s = self.s + DT * np.array([self.s[1], -WN2 * self.s[0] - TWO_ZW * self.s[1] + WN2 * d])
        return y


def vendor_velocity(sig: np.ndarray) -> np.ndarray:
    """The vendor's filtered derivative of a signal (gain 1), run over the whole record."""
    f = DFilter(1.0)
    return np.array([f.step(v) for v in sig])


def vendor_terms(x: np.ndarray, th: np.ndarray, k0: int, kp_x: float) -> dict:
    """The vendor controller's terms from sample k0 (enable) on. th: raw angle, 0 upright."""
    e_th, e_x = -th[k0:], -x[k0:]
    fth, fx = DFilter(KD_TH), DFilter(KD_X)
    d_th = np.array([fth.step(v) for v in e_th])
    d_x = np.array([fx.step(v) for v in e_x])
    i_th = KI_TH * DT * np.concatenate([[0.0], np.cumsum(e_th)[:-1]])
    i_x = KI_X * DT * np.concatenate([[0.0], np.cumsum(e_x)[:-1]])
    terms = {"P_th": KP_TH * e_th, "I_th": i_th, "D_th": d_th, "P_x": -kp_x * e_x, "I_x": -i_x, "D_x": -d_x}
    terms["u"] = np.sum(list(terms.values()), axis=0)
    return terms


def replay(x, th, u_V):
    obs = FrozenObserver(load_p(), delay=True)
    e = np.array([obs.step(np.array([x[k], 2 * np.pi - th[k]]), N_PER_V * u_V[k]) for k in range(len(x))])
    return np.column_stack([e[:, 0], e[:, 1], 2 * np.pi - e[:, 2], -e[:, 3]])     # logged units


def compare_window(est, ven, ref_slow, ref_fast, m, min_ref):
    out = {}
    for lab, v in (("observer", est), ("vendor", ven)):
        s1 = A.score(v, ref_slow, m, min_ref)
        s2 = A.score(v, ref_fast, m, min_ref)
        out[lab] = {"err vs SG0.301": s1["rms"], "err <10Hz": s1["below10"], "err >10Hz": s1["above10"],
                    "lag [ms]": s1["lag_ms"], "gain": s1["gain"], "err vs SG0.101": s2["rms"],
                    "noise >10Hz (estimate)": s1["noise"]}
    d = est[m] - ven[m]
    r, e = ven[m] - ven[m].mean(), est[m] - est[m].mean()
    lags = np.arange(-50, 51)
    n = len(r)
    cc = [np.dot(e[max(L, 0):n + min(L, 0)], r[max(-L, 0):n - max(L, 0)]) for L in lags]
    out["observer - vendor"] = {"RMS diff": A.rms(d), "corr": float(np.corrcoef(est[m], ven[m])[0, 1]),
                                "lag of observer behind vendor [ms]": float(lags[int(np.argmax(cc))])}
    return out


# ---------------------------------------------------------------------- closed-loop simulation
def sim_vendor(pp, po, th_src: str, x_src: str, T: float, phi0: float, w0: float, switch_at: float | None = None,
               n_per_v: float = N_PER_V, clip_obs_u: bool = True, obs_err: tuple = (0.0, 0.0), kp_x: float = 8.0):
    """Vendor PID on the plant. phi0 [rad] raw-angle convention (0 upright, the vendor's theta) at the
    catch, w0 its rate. th_src / x_src: 'vendor' or 'observer'. switch_at: the angle D path goes from
    vendor to observer at that time. obs_err: the observer's (angle, angle-rate) error at the catch in
    the logged convention, e.g. what the hand lift left on the rig; (0, 0) = converged. The plant is in
    the model convention (phi_m = -theta_vendor); the observer's input is 2 pi - raw angle, as on the rig."""
    N = int(T / DT)
    z = np.array([0.0, 0.0, -phi0, -w0])                  # [x, x_dot, phi_m, phi_m_dot]
    obs = FrozenObserver(po, delay=True)
    # the observer has been running since the model started: its state at the catch is the true state
    # plus the given error (model convention: angle 2 pi - logged, so logged errors change sign)
    obs.q = np.array([np.round(z[0] / X_Q) * X_Q, 2 * np.pi + z[2] - obs_err[0]])
    obs.qd = np.array([z[1], z[3] - obs_err[1]])
    obs.pf, obs.nu = np.zeros(2), np.zeros(2)
    fth, fx = DFilter(KD_TH), DFilter(KD_X)
    i_th = i_x = 0.0
    u_prev = 0.0
    xs, ths, us = np.zeros(N), np.zeros(N), np.zeros(N)

    def f(zz, uN):
        a = accel(pp, zz[[0, 2]], zz[[1, 3]], uN)
        return np.array([zz[1], a[0], zz[3], a[1]])

    for k in range(N):
        t = k * DT
        xm = np.round(z[0] / X_Q) * X_Q
        th_v = -np.round(z[2] / A_Q) * A_Q                  # vendor raw angle, 0 upright
        est = obs.step(np.array([xm, 2 * np.pi - th_v]), N_PER_V * u_prev)   # logged convention input
        w_obs, v_obs = -est[3], est[1]                      # logged angle rate, cart velocity
        d_th_v = fth.step(-th_v)                            # D_th * filtered d(0 - th)/dt
        d_x_v = fx.step(-xm)
        use_obs_th = th_src == "observer" or (switch_at is not None and t >= switch_at)
        d_th = -KD_TH * w_obs if use_obs_th else d_th_v
        d_x = -KD_X * v_obs if x_src == "observer" else d_x_v
        u = KP_TH * (-th_v) + KI_TH * i_th + d_th - (kp_x * (-xm) + KI_X * i_x + d_x)
        i_th += DT * (-th_v)
        i_x += DT * (-xm)
        u_dac = float(np.clip(u, -2.5, 2.5))
        uN = n_per_v * u_dac
        k1 = f(z, uN); k2 = f(z + 0.5 * DT * k1, uN); k3 = f(z + 0.5 * DT * k2, uN); k4 = f(z + DT * k3, uN)
        xs[k], ths[k], us[k] = z[0], -z[2], u
        z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        u_prev = u_dac if clip_obs_u else u
        if abs(z[2]) > 0.6 or abs(z[0]) > 0.3 or not np.all(np.isfinite(z)):
            return {"balanced": False, "failed at [s]": round(t, 3), "max |angle| [mrad]": 1e3 * float(np.abs(ths[:k + 1]).max()),
                    "max |x| [m]": float(np.abs(xs[:k + 1]).max())}
    t = np.arange(N) * DT
    late = t > T - 10.0
    out = {"balanced": True, "failed at [s]": np.nan,
           "max |angle| [mrad]": 1e3 * float(np.abs(ths).max()),
           "angle std, last 10 s [mrad]": 1e3 * float(ths[late].std()),
           "max |x| [m]": float(np.abs(xs).max()),
           "x std, last 10 s [mm]": 1e3 * float(xs[late].std()),
           "u step RMS, last 10 s [mV/ms]": 1e3 * A.rms(np.diff(us[late])),
           "u std, last 10 s [V]": float(us[late].std())}
    if switch_at is not None:
        w = (t >= switch_at) & (t < switch_at + 2.0)
        b = (t >= switch_at - 2.0) & (t < switch_at)
        out["angle bump after switch [mrad]"] = 1e3 * float(np.abs(ths[w]).max() - np.abs(ths[b]).max())
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    a = np.loadtxt(CSV, delimiter=",", skiprows=1)
    t, x, th, u = a.T
    dt = np.diff(t)
    k0 = int(np.flatnonzero(th <= ENABLE_BELOW)[0])
    en = th <= ENABLE_BELOW
    print(f"1. {len(t)} rows, {t[-1]:.3f} s, step {1e3 * dt.min():.3f}-{1e3 * dt.max():.3f} ms, NaN {int(np.isnan(a).sum())}")
    print(f"   enabled from t = {t[k0]:.3f} s (angle {th[k0]:.4f} rad); enable edges: {int(np.abs(np.diff(en.astype(int))).sum())}; "
          f"command zero while disabled: {bool(np.all(u[~en] == 0))}")
    print(f"   angle wraps: none (min {th.min():.4f} rad, max {th.max():.4f}); cart [{x.min():.4f}, {x.max():.4f}] m")
    k_min = int(np.argmin(u))
    print(f"   command minimum {u[k_min]:.3f} V at t = {t[k_min]:.3f} s ({1e3 * (t[k_min] - t[k0]):.0f} ms after enable); "
          f"|u| > 2.5 V for {int((np.abs(u) > 2.5).sum())} samples, {t[np.abs(u) > 2.5][0]:.3f}-{t[np.abs(u) > 2.5][-1]:.3f} s")

    # 2. reconstruction
    fit_cols = vendor_terms(x, th, k0, 1.0)
    cols = {"th": th[k0:], "I_th": fit_cols["I_th"] / KI_TH * -1, "th_dot_f": -fit_cols["D_th"] / KD_TH,
            "x": x[k0:], "I_x": fit_cols["I_x"] / KI_X * -1, "x_dot_f": -fit_cols["D_x"] / KD_X * -1, "const": np.ones(len(t) - k0)}
    M = np.column_stack(list(cols.values()))
    c, *_ = np.linalg.lstsq(M, u[k0:], rcond=None)
    fit = dict(zip(cols, c))
    res_fit = u[k0:] - M @ c
    print("\n2. Free fit of u (enabled part):", {k: round(float(v), 4) for k, v in fit.items()},
          f"residual RMS {1e3 * A.rms(res_fit):.3g} mV")
    kp_x = float(round(fit["x"], 3))
    rows = []
    for lab, kp in (("as read (P_x = 3)", KP_X_READ), (f"fitted (P_x = {kp_x:g})", kp_x)):
        T = vendor_terms(x, th, k0, kp)
        r = u[k0:] - T["u"]
        rows.append({"gains": lab, "residual RMS [mV]": 1e3 * A.rms(r), "residual max [mV]": 1e3 * float(np.abs(r).max())})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    T = vendor_terms(x, th, k0, kp_x)
    kick = pd.DataFrame({k: v[:25] for k, v in T.items()})
    kick.insert(0, "t [s]", t[k0:k0 + 25])
    kick.insert(1, "logged u", u[k0:k0 + 25])
    kick.to_csv(OUT / "terms_at_enable.csv", index=False)
    print("   terms at switch-on (V), every 3rd ms:\n", kick.iloc[::3].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 3. velocities: vendor rebuild, observer replay, references
    w_ven = vendor_velocity(th)
    v_ven = vendor_velocity(x)
    est_log = replay(x, th, u)
    est_clip = replay(x, th, np.clip(u, -2.5, 2.5))
    refs = {}
    for win in (301, 101):
        refs[win] = (savgol_filter(th, win, 3, deriv=1, delta=DT), savgol_filter(x, win, 3, deriv=1, delta=DT))
    windows = {"hanging still (0.2-1.3 s)": (t > 0.2) & (t < 1.3),
               "hand lift (1.3 s - enable)": (t > 1.3) & (t < t[k0]),
               "catch (enable - enable+1 s)": (t >= t[k0]) & (t < t[k0] + 1.0),
               "balanced (6-29.8 s)": (t > 6.0) & (t < 29.8)}
    rows = []
    for wl, m in windows.items():
        for sig, est_i, ven, (rs, rf), mr in (("angle rate [mrad/s]", 3, w_ven, (refs[301][0], refs[101][0]), 0.02),
                                              ("cart velocity [mm/s]", 1, v_ven, (refs[301][1], refs[101][1]), 0.003)):
            for elab, E in (("observer (u as logged)", est_log), ("observer (u clipped)", est_clip)):
                cw = compare_window(E[:, est_i], ven, rs, rf, m, mr)
                for src in ("observer", "vendor"):
                    if src == "vendor" and elab != "observer (u as logged)":
                        continue
                    lab = elab if src == "observer" else "vendor filtered derivative"
                    row: Dict[str, Any] = {"window": wl, "signal": sig, "source": lab}
                    row.update({k: (1e3 * v if k not in ("lag [ms]", "gain") else v) for k, v in cw[src].items()})
                    if src == "observer":
                        row.update({"RMS diff to vendor": 1e3 * cw["observer - vendor"]["RMS diff"],
                                    "corr with vendor": cw["observer - vendor"]["corr"],
                                    "lag behind vendor [ms]": cw["observer - vendor"]["lag of observer behind vendor [ms]"]})
                    rows.append(row)
    df_vel = pd.DataFrame(rows)
    df_vel.to_csv(OUT / "velocities.csv", index=False)
    print("\n3. Velocities (error columns in mrad/s or mm/s)\n",
          df_vel.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    # observer angle residual (does the model hold upright?)
    res = []
    for wl, m in windows.items():
        res.append({"window": wl, "angle residual RMS [mrad]": 1e3 * A.rms((est_log[:, 2] - th)[m]),
                    "cart residual RMS [mm]": 1e3 * A.rms((est_log[:, 0] - x)[m]),
                    "observer angle-rate error at enable [rad/s]": float(est_log[k0, 3] - refs[101][0][k0])})
    df_res = pd.DataFrame(res)
    df_res.to_csv(OUT / "observer_residuals.csv", index=False)
    print("\n   observer tracking residuals\n", df_res.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    # what the observer would have put into the angle D path vs the vendor's own
    m = windows["balanced (6-29.8 s)"]
    dth_ven = -KD_TH * w_ven
    dth_obs = -KD_TH * est_log[:, 3]
    print(f"   angle D-path output, balanced: vendor RMS {A.rms(dth_ven[m]):.3f} V (above 10 Hz {A.rms(A.filtfilt(A.B_HI, A.A_HI, dth_ven)[m]):.3f} V), "
          f"observer RMS {A.rms(dth_obs[m]):.3f} V (above 10 Hz {A.rms(A.filtfilt(A.B_HI, A.A_HI, dth_obs)[m]):.3f} V)")
    w_err_at_enable = float(est_log[k0, 3] - refs[101][0][k0])

    # figure
    fig, ax = plt.subplots(3, 1, figsize=(13, 9))
    m1 = (t > 1.0) & (t < 5.5)
    ax[0].plot(t[m1], refs[101][0][m1], "k", lw=1, label="reference (SG 0.101 s)")
    ax[0].plot(t[m1], w_ven[m1], lw=0.6, label="vendor filtered derivative")
    ax[0].plot(t[m1], est_log[m1, 3], lw=1, label="observer (shadow, offline)")
    ax[0].axvline(t[k0], color="r", lw=0.6)
    ax[0].set_ylabel("angle rate [rad/s]"); ax[0].legend(fontsize=8); ax[0].set_title("Hand lift and catch (red: enable)")
    m2 = (t > 14) & (t < 17)
    ax[1].plot(t[m2], w_ven[m2], lw=0.6, label="vendor filtered derivative")
    ax[1].plot(t[m2], est_log[m2, 3], lw=1.2, label="observer")
    ax[1].plot(t[m2], refs[101][0][m2], "k", lw=1, label="reference (SG 0.101 s)")
    ax[1].set_ylabel("angle rate [rad/s]"); ax[1].legend(fontsize=8); ax[1].set_title("Balanced, 14-17 s")
    ax[2].plot(t[m2], v_ven[m2], lw=0.6, label="vendor"); ax[2].plot(t[m2], est_log[m2, 1], lw=1.2, label="observer")
    ax[2].plot(t[m2], refs[101][1][m2], "k", lw=1, label="reference")
    ax[2].set_ylabel("cart velocity [m/s]"); ax[2].set_xlabel("time [s]"); ax[2].legend(fontsize=8)
    for q in ax:
        q.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "velocities.png", dpi=120); plt.close()

    # 4. closed-loop simulation
    print("\n4. Closed-loop simulation of the vendor controller (plant: balance_sim.py's rigid-pendulum plant)", flush=True)
    pp, po = physical(plant_params()), load_p()
    w_catch = float(refs[101][0][k0])
    print(f"   catch state from the log: angle {th[k0]:.3f} rad, rate {w_catch:.2f} rad/s; observer rate error at enable {w_err_at_enable:.2f} rad/s")
    err_enable = (float(est_clip[k0, 2] - th[k0]), w_err_at_enable)
    print(f"   observer error at enable (replay): angle {err_enable[0]:.3f} rad, rate {err_enable[1]:.3f} rad/s")
    base: Dict[str, Any] = dict(T=30.0, phi0=float(th[k0]), w0=w_catch, kp_x=kp_x)
    cases: List[Tuple[str, Dict[str, Any]]] = [
        ("vendor, both D paths (as supplied)", dict(th_src="vendor", x_src="vendor")),
        ("observer in angle D from the catch, observer converged", dict(th_src="observer", x_src="vendor")),
        ("observer in angle D from the catch, with the rig's error at enable", dict(th_src="observer", x_src="vendor", obs_err=err_enable)),
        ("  ... and the command into the observer unclipped", dict(th_src="observer", x_src="vendor", obs_err=err_enable, clip_obs_u=False)),
        ("vendor at the catch, angle D switched to observer at +3 s", dict(th_src="vendor", x_src="vendor", obs_err=err_enable, switch_at=3.0)),
        ("vendor at the catch, angle D switched to observer at +10 s", dict(th_src="vendor", x_src="vendor", obs_err=err_enable, switch_at=10.0)),
        ("observer in both D paths, converged", dict(th_src="observer", x_src="observer")),
    ]
    rows = []
    for lab, kw in cases:
        rows.append({"case": lab, **sim_vendor(pp, po, **base, **kw)})
    for npv in (5.0, 12.0):
        rows.append({"case": f"motor {npv:g} N/V (observer assumes 8): vendor", **sim_vendor(pp, po, th_src="vendor", x_src="vendor", n_per_v=npv, **base)})
        rows.append({"case": f"motor {npv:g} N/V: switch to observer at +10 s", **sim_vendor(pp, po, th_src="vendor", x_src="vendor", n_per_v=npv, obs_err=err_enable, switch_at=10.0, **base)})
        rows.append({"case": f"motor {npv:g} N/V: observer from the catch, converged", **sim_vendor(pp, po, th_src="observer", x_src="vendor", n_per_v=npv, **base)})
    df_sim = pd.DataFrame(rows)
    df_sim.to_csv(OUT / "closed_loop_sim.csv", index=False)
    print(df_sim.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
