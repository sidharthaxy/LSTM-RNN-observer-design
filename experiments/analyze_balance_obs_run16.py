#!/usr/bin/env python3
"""
Run 16 (2 Dec 2026): upright balancing with the frozen E observer in the vendor controller's angle D path
from BEFORE the catch (data/rig_2026-12-02/run16_balance_obs.csv), against run15's observer section and
the vendor sections of run13-run15; and why the 1 Dec simulation predicted failure for this case.

  1. Data quality, port test (command clipped to +-2.5 V), switch state: the angle D term actually applied
     (command minus the rest of the vendor law) against -1.8 est4.
  2. The catch: observer error at the enable, command and cart in the first 2 s, margins to +-2.5 V and
     to the 0.3 m safety stop, settling; run13-run15 (vendor D at the catch) for reference.
  3. Balancing (enable + 6 s to the end) against run15 (observer section, vendor sections), run14, run13.
  4. The prediction. experiments/analyze_vendor_run13.py simulated "observer from the catch" from run13's
     catch state, with the observer's angle and rate set to the logged errors but its auxiliary filter
     states (p_f, nu) at zero, and predicted a cart runaway. Here the same plant is started from each
     run's real catch: the plant state from the recording and, as option, the observer's FULL state at
     the enable taken from a replay of the frozen observer on the recording (what the live block had).

Usage:   python experiments/analyze_balance_obs_run16.py
Outputs: results/rig_2026-12-02/{run16_catch.csv, run16_sections.csv, catch_prediction.csv, run16.png}
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "rig"))
import analyze_balance_obs_run15 as R15  # noqa: E402
import analyze_vendor_run13 as V  # noqa: E402
from closed_loop_sim import plant_params  # noqa: E402
from frozen_observer import DT, N_PER_V, FrozenObserver, accel, compare_trace, load_p, physical  # noqa: E402

D2 = ROOT / "data" / "rig_2026-12-02"
RUN16, RUN15, RUN14 = D2 / "run16_balance_obs.csv", D2 / "run15_balance_obs.csv", D2 / "run14_balance_shadow.csv"
RUN13 = ROOT / "data" / "rig_2026-12-01" / "run13_vendor_asis.csv"
OUT = ROOT / "results" / "rig_2026-12-02"
X_Q, A_Q = 0.078 / 1024, 2 * np.pi / 2048


# ---------------------------------------------------------------------- the catch on the rig
def catch_row(path: Path, d_source: str) -> dict:
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    t, x, th, u = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    k0 = int(np.flatnonzero(th <= 0.2)[0])
    ref = savgol_filter(th, 101, 3, deriv=1, delta=DT)
    m = (t >= t[k0]) & (t < t[k0] + 2.0)
    lvl = float(th[(t > t[k0] + 8.0) & (t < t[k0] + 14.0)].mean())     # where it balances (an encoder-zero error shifts it)
    row = {"run": path.stem, "angle D at the catch": d_source, "enable [s]": float(t[k0]),
           "angle rate at the catch [rad/s]": float(ref[k0])}
    if a.shape[1] >= 8:
        est = a[:, 4:8]
        row["observer angle error at the catch [rad]"] = float(est[k0, 2] - th[k0])
        row["observer rate error at the catch [rad/s]"] = float(est[k0, 3] - ref[k0])
        late = np.flatnonzero(np.abs(est[k0:k0 + 5000, 3] - ref[k0:k0 + 5000]) > 0.3)
        row["observer rate error < 0.3 rad/s after [s]"] = (late[-1] + 1) * DT if late.size else 0.0
    row.update({"command min / max, first 2 s [V]": f"{u[m].min():.2f} / {u[m].max():.2f}",
                "time beyond +-2.5 V [ms]": int((np.abs(u[m]) > 2.5).sum()),
                "cart max |x|, first 2 s [m]": float(np.abs(x[m]).max()),
                "margin to the 0.3 m stop [m]": 0.3 - float(np.abs(x[m]).max()),
                "cart travel, first 2 s [mm]": 1e3 * float(np.ptp(x[m])),
                "angle overshoot past upright [mrad]": 1e3 * float(th[m].min()),
                "balanced angle level [mrad]": 1e3 * lvl,
                "settled within 20 mrad of that level after [s]": (np.flatnonzero(np.abs(th[k0:k0 + 10000] - lvl) > 0.02)[-1] + 1) * DT})
    return row


# ---------------------------------------------------------------------- simulation from a real catch
def catch_state(path: Path) -> dict:
    """Plant state at the enable from the recording (model convention), and the frozen observer's full
    state there from a replay of the recording (as the live block had it; command clipped to +-2.5 V)."""
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    x, th, u = a[:, 1], a[:, 2], np.clip(a[:, 3], -2.5, 2.5)
    k0 = int(np.flatnonzero(th <= 0.2)[0])
    v = savgol_filter(x, 101, 3, deriv=1, delta=DT)
    w = savgol_filter(th, 101, 3, deriv=1, delta=DT)
    obs = FrozenObserver(load_p(), delay=True)
    for k in range(k0):
        obs.step(np.array([x[k], 2 * np.pi - th[k]]), N_PER_V * u[k])
    q, qd = np.array(obs.q, dtype=float), np.array(obs.qd, dtype=float)
    return {"z": np.array([x[k0], v[k0], -th[k0], -w[k0]]),            # [x, x_dot, phi_m, phi_m_dot], phi_m = -theta_vendor
            "obs": (q, qd, np.array(obs.pf, dtype=float), np.array(obs.nu, dtype=float), float(obs.u_prev)),
            "err": (float((2 * np.pi - q[1]) - th[k0]), float(-qd[1] - w[k0]))}


def sim_catch(pp, z0, obs_state, d_src: str, T: float = 20.0, n_per_v: float = N_PER_V, simple_init: tuple | None = None):
    """Vendor PID from the enable on (integrators and D filters start at zero, as in the Enabled subsystem),
    angle D from the vendor path or -1.8 est4. obs_state: the observer's full state at the enable; or
    simple_init = (angle error, rate error) in the logged convention with p_f = nu = 0 (the 1 Dec setup)."""
    N = int(T / DT)
    z = np.asarray(z0, dtype=float).copy()
    obs = FrozenObserver(load_p(), delay=True)
    if simple_init is None:
        q0, qd0, pf0, nu0, u0 = obs_state
        obs.q, obs.qd, obs.pf, obs.nu, obs.u_prev = np.copy(q0), np.copy(qd0), np.copy(pf0), np.copy(nu0), float(u0)
    else:
        obs.q = np.array([np.round(z[0] / X_Q) * X_Q, 2 * np.pi + z[2] - simple_init[0]])
        obs.qd = np.array([z[1], z[3] - simple_init[1]])
        obs.pf, obs.nu = np.zeros(2), np.zeros(2)
    fth, fx = V.DFilter(V.KD_TH), V.DFilter(V.KD_X)
    i_th = i_x = 0.0
    xs, ths, us = np.zeros(N), np.zeros(N), np.zeros(N)
    u_prev = 0.0

    def f(zz, uN):
        acc = accel(pp, zz[[0, 2]], zz[[1, 3]], uN)
        return np.array([zz[1], acc[0], zz[3], acc[1]])

    for k in range(N):
        xm = np.round(z[0] / X_Q) * X_Q
        th_v = -np.round(z[2] / A_Q) * A_Q
        est = obs.step(np.array([xm, 2 * np.pi - th_v]), obs.u_prev if k == 0 else N_PER_V * u_prev)
        d_th_v = fth.step(-th_v)
        d_x = fx.step(-xm)
        d_th = -V.KD_TH * (-est[3]) if d_src == "observer" else d_th_v
        u = V.KP_TH * (-th_v) + V.KI_TH * i_th + d_th - (8.0 * (-xm) + V.KI_X * i_x + d_x)
        i_th += DT * (-th_v)
        i_x += DT * (-xm)
        u_prev = float(np.clip(u, -2.5, 2.5))
        uN = n_per_v * u_prev
        k1 = f(z, uN); k2 = f(z + 0.5 * DT * k1, uN); k3 = f(z + 0.5 * DT * k2, uN); k4 = f(z + DT * k3, uN)
        xs[k], ths[k], us[k] = z[0], -z[2], u
        z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if abs(z[2]) > 0.6 or abs(z[0]) > 0.3 or not np.all(np.isfinite(z)):
            return {"caught": False, "failed at [s]": round(k * DT, 3), "max |x| [m]": float(np.abs(xs[:k + 1]).max()),
                    "min u [V]": float(us[:k + 1].min())}
    late = slice(N // 2, N)
    return {"caught": True, "failed at [s]": np.nan, "max |x| [m]": float(np.abs(xs).max()), "min u [V]": float(us.min()),
            "angle std, 2nd half [mrad]": 1e3 * float(ths[late].std())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    a = np.loadtxt(RUN16, delimiter=",", skiprows=1)
    t, x, th, u, est, c9 = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4:8], a[:, 9]
    k0 = int(np.flatnonzero(th <= 0.2)[0])
    en = th <= 0.2
    print(f"1. run16: {len(t)} rows, {t[-1]:.3f} s, step {1e3 * np.diff(t).min():.3f}-{1e3 * np.diff(t).max():.3f} ms, NaN {int(np.isnan(a).sum())}, "
          f"obs_flag nonzero {int((a[:, 10] != 0).sum())}; angle pi at start ({th[0]:.6f}); enable {t[k0]:.3f} s, edges "
          f"{int(np.abs(np.diff(en.astype(int))).sum())}; command 0 while disabled: {bool(np.all(u[~en] == 0))}")
    rr = compare_trace(a)
    print(f"   port test (+-2.5 V): {'PASS' if rr['pass'] else 'MISMATCH from row %s' % rr['first_bad']}, max diff "
          f"{np.array2string(rr['max_diff'], precision=2)}, sign ties {len(rr['ties'])}")
    T = V.vendor_terms(x, th, k0, 8.0)
    applied = u[k0:] - (T["u"] - T["D_th"])
    print(f"   angle D term applied = -1.8 est4 over the whole enabled run to {np.abs(applied + 1.8 * est[k0:, 3]).max():.2g} V "
          f"(the observer from the first sample of the catch; the copied vendor path cancels the vendor's exactly)")

    C = pd.DataFrame([catch_row(RUN16, "observer"), catch_row(RUN15, "vendor"), catch_row(RUN14, "vendor"), catch_row(RUN13, "vendor")])
    C.to_csv(OUT / "run16_catch.csv", index=False)
    print("\n2. THE CATCH\n", C.T.to_string())

    # 3. balancing sections
    d16 = R15.load(RUN16)
    D16 = np.zeros(len(t)); D16[k0:] = applied
    rows = [R15.section(d16, (t >= t[k0] + 6.0) & (t < t[-1] - 0.2), "run16 observer from the catch, enable+6 s to end", D16)]
    s15 = pd.read_csv(OUT / "sections.csv")
    S = pd.concat([pd.DataFrame(rows), s15[~s15.section.str.contains("half")]], ignore_index=True)
    S.to_csv(OUT / "run16_sections.csv", index=False)
    cols = ["section", "length [s]", "angle wobble std [mrad]", "angle RMS about 0 [mrad]", "angle peak |dev from mean| [mrad]",
            "angle slow <1 Hz std [mrad]", "angle fast wobble >1 Hz std [mrad]", "angle rate RMS [mrad/s]", "cart std [mm]",
            "cart peak-to-peak [mm]", "command std [V]", "command >10 Hz RMS [mV]", "command step RMS [mV/ms]"]
    print("\n3. BALANCING\n", S[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # 4. the prediction
    pp = physical(plant_params())
    st16, st13, st14 = catch_state(RUN16), catch_state(RUN13), catch_state(RUN14)
    for nm, st in (("run16", st16), ("run14", st14), ("run13", st13)):
        print(f"   {nm} catch: plant state {np.round(st['z'], 3)}, observer error (angle, rate) {np.round(st['err'], 3)}, "
              f"filter states p_f {np.round(st['obs'][2], 2)}, nu {np.round(st['obs'][3], 3)}")
    old_err = (0.558, -0.556)
    z13_old = np.array([0.0, 0.0, -0.199, 1.49])                # the 1 Dec simulation: cart at rest at 0, run13's angle and rate
    cases = [
        ("1 Dec setup: run13 angle/rate, cart at rest, observer error with p_f = nu = 0", z13_old, None, old_err, 8.0),
        ("run16 catch, observer error with p_f = nu = 0", st16["z"], None, st16["err"], 8.0),
        ("run16 catch, observer full state from the replay", st16["z"], st16["obs"], None, 8.0),
        ("run16 catch, full state, motor 6 N/V", st16["z"], st16["obs"], None, 6.0),
        ("run16 catch, full state, motor 12 N/V", st16["z"], st16["obs"], None, 12.0),
        ("run14 catch (faster, -1.0 rad/s), full state", st14["z"], st14["obs"], None, 8.0),
        ("run13 catch (fastest, -1.5 rad/s), full state", st13["z"], st13["obs"], None, 8.0),
        ("run13 catch, full state, motor 12 N/V", st13["z"], st13["obs"], None, 12.0),
        ("run13 catch, observer error with p_f = nu = 0", st13["z"], None, st13["err"], 8.0),
    ]
    rows = []
    for lab, z0, ost, simple, npv in cases:
        r = sim_catch(pp, z0, ost, "observer", n_per_v=npv, simple_init=simple)
        rv = sim_catch(pp, z0, ost if ost is not None else st16["obs"], "vendor", n_per_v=npv)
        rows.append({"case": lab, "observer D: caught": r["caught"], "failed at [s]": r["failed at [s]"], "max |x| [m]": r["max |x| [m]"],
                     "min u [V]": r["min u [V]"], "vendor D, same start: caught": rv["caught"], "vendor D max |x| [m]": rv["max |x| [m]"]})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "catch_prediction.csv", index=False)
    print("\n4. THE PREDICTION (simulated catch, plant of balance_sim.py)\n", P.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # figure: the catch, run16 vs run15
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for path, lab, c in ((RUN16, "run16: observer at the catch", "#4a3aa7"), (RUN15, "run15: vendor at the catch", "#eb6834")):
        b = np.loadtxt(path, delimiter=",", skiprows=1)
        kk = int(np.flatnonzero(b[:, 2] <= 0.2)[0])
        s = slice(max(kk - 500, 0), kk + 4000)
        tt = b[s, 0] - b[kk, 0]
        ax[0].plot(tt, 1e3 * b[s, 2], color=c, lw=0.9, label=lab)
        ax[1].plot(tt, 1e3 * b[s, 1], color=c, lw=0.9)
        ax[2].plot(tt, b[s, 3], color=c, lw=0.6)
    ax[0].set_ylim(-80, 220); ax[0].set_ylabel("angle from upright [mrad]"); ax[0].legend(fontsize=8)
    ax[1].set_ylabel("cart [mm]"); ax[2].set_ylabel("command [V]"); ax[2].axhline(2.5, color="k", lw=0.5, ls="--")
    ax[2].axhline(-2.5, color="k", lw=0.5, ls="--"); ax[2].set_xlabel("time from the catch (enable) [s]")
    for q in ax:
        q.grid(alpha=0.3)
    ax[0].set_title("The catch with the observer's rate in the angle D path (run16) and with the vendor's (run15)")
    plt.tight_layout(); plt.savefig(OUT / "run16.png", dpi=120); plt.close()
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
