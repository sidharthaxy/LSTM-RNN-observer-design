#!/usr/bin/env python3
"""
Evaluation of the clean repeats of 1 Dec 2026 (data/rig_2026-12-01): swing damping at K_th 0.2 and 0.4
with the dirty derivative and with the frozen E observer in control, the large swing, and the live
flag test. Same metrics as experiments/analyze_rig_2026_11_30.py, whose helpers it uses.

Differences from the 30 Nov analysis:
  - every run started with the pendulum hanging still, so the angle zero needs no correction;
  - each run begins with a hand lift: the release is the last quiet sample (|reference rate| < 0.2
    rad/s) before the largest swing rate, and every metric starts there (velocity scores 1 s later);
  - the port test is frozen_observer.compare_trace, which reports sign ties apart from mismatches.

Usage:   python experiments/analyze_rig_2026_12_01.py
Outputs: results/rig_2026-12-01/*.csv, damping.png, run_log via stdout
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
import analyze_rig_2026_11_30 as A  # noqa: E402
from frozen_observer import compare_trace  # noqa: E402

DATA = ROOT / "data" / "rig_2026-12-01"
OUT = ROOT / "results" / "rig_2026-12-01"
RUNS = {  # name: K_th
    "run10_damp_k02_dirty_v2": 0.2, "run10_damp_k02_obs_v2": 0.2,
    "run10_damp_k04_dirty_v2": 0.4, "run10_damp_k04_obs_v2": 0.4,
    "run11_largeswing_trial2": 0.0,
}


def load(name: str):
    a = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1)
    return a, {"t": a[:, 0], "x": a[:, 1], "ang": a[:, 2], "u": a[:, 3], "est": a[:, 4:8],
               "vx_d": a[:, 8], "w_d": a[:, 9], "flag": a[:, 10]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    port, ctrl, vel, damp, store = [], [], [], [], {}
    for name, K in RUNS.items():
        print(f"{name} ...", flush=True)
        a, d = load(name)
        t, x, ang, u = d["t"], d["x"], d["ang"], d["u"]

        r = compare_trace(a)
        port.append({"run": name, "rows": len(t), "largest step [ms]": 1e3 * float(np.diff(t).max()),
                     "NaN": int(np.isnan(a).sum()), "obs_flag nonzero": int((d["flag"] != 0).sum()),
                     "max |live-Python| rate [rad/s]": float(r["max_diff"][3]),
                     "max |live-Python| x_dot [m/s]": float(r["max_diff"][1]),
                     "sign ties": len(r["ties"]), "tie times [s]": " ".join(f"{q['t']:.3f}" for q in r["ties"]),
                     "result": "PASS" if r["pass"] else f"MISMATCH from row {r['first_bad']}"})

        cs = A.control_source(d, K, None)
        ctrl.append({"run": name, "K_th": K, "in control": cs["sources"], "fitted gains": cs["fit x, v_x, w, const"]})

        dev = np.degrees(ang - np.pi)
        centre, _ = A.hanging_centre(t, dev)
        ref_w = savgol_filter(ang, A.SG_WIN, 3, deriv=1, delta=1 / A.FS)
        ref_v = savgol_filter(x, A.SG_WIN, 3, deriv=1, delta=1 / A.FS)
        k_big = int(np.argmax(np.abs(ref_w)))
        rel = float(t[np.flatnonzero(np.abs(ref_w[:k_big]) < 0.2)[-1]])
        phi = dev - centre

        m = (t > rel + 1.0) & (t < t[-1] - 0.2)
        for lab, v_est, w_est in (("observer", d["est"][:, 1], d["est"][:, 3]), ("dirty", d["vx_d"], d["w_d"])):
            sp, sc = A.score(w_est, ref_w, m, 0.05), A.score(v_est, ref_v, m, 0.005)
            vel.append({"run": name, "source": lab,
                        "pend err [mrad/s]": 1e3 * sp["rms"], "pend <10Hz": 1e3 * sp["below10"],
                        "pend >10Hz": 1e3 * sp["above10"], "pend lag [ms]": sp["lag_ms"], "pend gain": sp["gain"],
                        "cart err [mm/s]": 1e3 * sc["rms"], "cart <10Hz": 1e3 * sc["below10"],
                        "cart lag [ms]": sc["lag_ms"]})

        w_err = d["est"][:, 3] - ref_w
        lift = (t > 0.2) & (t < rel)
        late_big = np.flatnonzero((np.abs(w_err) > 0.1) & (t > rel) & (t < rel + 2.0))
        mm = (t > rel) & (t < t[-1] - 0.2)
        hp, st = A.chatter(u, mm)
        dc = A.decay(t, phi, t0=rel - 0.01)
        t5 = dc["time to < 5 deg [s]"]
        damp.append({"run": name, "K_th": K, "hanging pos [deg]": centre, "release [s]": rel,
                     "angle at release [deg]": float(phi[np.searchsorted(t, rel)]),
                     "first peak after release [deg]": float(dc["_A"][np.flatnonzero(dc["_te"] > rel + 0.3)[0]]),
                     "last peak [deg]": dc["last peak [deg]"],
                     "release to < 5 deg [s]": t5 - rel if np.isfinite(t5) else np.nan,
                     "12 -> 5 deg measured [s]": dc["time 12 -> 5 deg (measured) [s]"],
                     "decay rate 12-4 deg [1/s]": dc["decay rate 12-4 deg [1/s]"],
                     "cart travel max-min [m]": float(x.max() - x.min()),
                     "peak |u| after release [V]": float(np.abs(u[mm]).max()),
                     "chatter step [mV/ms]": st, "chatter HP10 [mV]": hp,
                     "obs err during hand lift, max [rad/s]": float(np.abs(w_err[lift]).max()),
                     "obs err > 0.1 rad/s until [s after release]": float(t[late_big[-1]] - rel) if late_big.size else 0.0})
        store[name] = {"te": dc["_te"], "A": dc["_A"], "rel": rel, "t": t, "phi": phi, "w_err": w_err,
                       "ref_w": ref_w, "w_d": d["w_d"], "ang_res": d["est"][:, 2] - ang}

    # large swing by amplitude, from release + 1 s
    L = store["run11_largeswing_trial2"]
    after = L["te"] > L["rel"]
    env = np.interp(L["t"], L["te"][after], L["A"][after])
    rows = []
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 90), (90, 125)):
        mk = (env >= lo) & (env < hi) & (L["t"] > L["rel"] + 1.0) & (L["t"] < L["t"][-1] - 0.2)
        if mk.sum() < 300:
            continue
        rows.append({"swing amplitude [deg]": f"{lo}-{hi}", "seconds": mk.sum() / A.FS,
                     "observer [mrad/s]": 1e3 * A.rms(L["w_err"][mk]),
                     "observer, % of rate RMS": 100 * A.rms(L["w_err"][mk]) / A.rms(L["ref_w"][mk]),
                     "dirty [mrad/s]": 1e3 * A.rms((L["w_d"] - L["ref_w"])[mk]),
                     "rate RMS [rad/s]": A.rms(L["ref_w"][mk]),
                     "angle residual [mrad]": 1e3 * A.rms(L["ang_res"][mk])})

    # flag test
    fa = np.loadtxt(DATA / "run12_flagtest.csv", delimiter=",", skiprows=1)
    vals, cnt = np.unique(fa[:, 10], return_counts=True)
    flag = {"rows": len(fa), "flag values": dict(zip(vals.tolist(), cnt.tolist())),
            "estimates constant": bool(np.all(np.ptp(fa[:, 4:8], axis=0) == 0)),
            "pendulum/cart moved": bool(np.ptp(fa[:, 1]) > 0 or np.ptp(fa[:, 2]) > 0)}

    tables = {"port_test": pd.DataFrame(port), "control_source": pd.DataFrame(ctrl),
              "velocity_scores": pd.DataFrame(vel), "damping": pd.DataFrame(damp),
              "large_swing_by_amplitude": pd.DataFrame(rows)}
    for nm, df in tables.items():
        df.to_csv(OUT / f"{nm}.csv", index=False)
        print(f"\n{nm}\n", df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nflag test:", flag)
    (OUT / "flag_test.txt").write_text(f"{flag}\n")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name in RUNS:
        if not name.startswith("run10"):
            continue
        s = store[name]
        K = RUNS[name]
        ax.semilogy(s["te"] - s["rel"], s["A"], "-" if "obs" in name else "--", marker=".", ms=3,
                    color={0.2: "C1", 0.4: "C3"}[K], label=f"K {K}, {'observer' if 'obs' in name else 'dirty'}")
    ax.axhline(5, color="k", lw=0.5)
    ax.set_xlim(0, None)
    ax.set_xlabel("time after release [s]"); ax.set_ylabel("swing peak about hanging [deg]")
    ax.set_title("Swing damping, 1 Dec 2026 (solid: observer in control)"); ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout(); plt.savefig(OUT / "damping.png", dpi=120); plt.close()
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
