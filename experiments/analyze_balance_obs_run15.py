#!/usr/bin/env python3
"""
Upright balancing with the frozen E observer in the vendor controller's angle D path, 2 Dec 2026
(data/rig_2026-12-02/run15_balance_obs.csv), against the vendor-only sections of the same run and the
vendor-only runs run14_balance_shadow (2 Dec) and run13_vendor_asis (1 Dec).

  1. Data quality; the catch (enable: raw angle <= 0.2 rad) and the switch times, found from the command:
     the vendor law (u = -25 th - 0.1 int th - 1.8 th_dot_f + 8 x + 0.3 int x + 4 x_dot_f, rebuilt from
     the logged x and angle) reproduces the command exactly while the switch is on vendor; on the
     observer the switch adds -1.8 (est4 - vendor-style angle rate).
  2. Port test of the live observer (frozen_observer.compare_trace, command clipped to +-2.5 V as the
     Saturation on the observer's input).
  3. Sections: vendor before, observer, vendor after; angle wobble, cart motion, command chatter, and
     the bumps at the two flips; run14 and run13 (6-29.8 s) for reference.

Usage:   python experiments/analyze_balance_obs_run15.py
Outputs: results/rig_2026-12-02/{sections.csv, flips.csv, estimates.csv, balance_obs.png, summary.md}
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, filtfilt, savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "rig"))
import analyze_vendor_run13 as V  # noqa: E402
from frozen_observer import compare_trace  # noqa: E402

RUN15 = ROOT / "data" / "rig_2026-12-02" / "run15_balance_obs.csv"
RUN14 = ROOT / "data" / "rig_2026-12-02" / "run14_balance_shadow.csv"
RUN13 = ROOT / "data" / "rig_2026-12-01" / "run13_vendor_asis.csv"
OUT = ROOT / "results" / "rig_2026-12-02"
FS = 1000.0
B_HI10, A_HI10 = butter(4, 10.0, btype="high", fs=FS)
B_HI1, A_HI1 = butter(2, 1.0, btype="high", fs=FS)
B_LO1, A_LO1 = butter(2, 1.0, btype="low", fs=FS)
A_Q = 2 * np.pi / 2048


def rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(v ** 2)))


def load(path: Path) -> Dict[str, Any]:
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    d: Dict[str, Any] = {"a": a, "t": a[:, 0], "x": a[:, 1], "th": a[:, 2], "u": a[:, 3]}
    if a.shape[1] >= 10:
        d.update({"est": a[:, 4:8], "c8": a[:, 8], "c9": a[:, 9]})
    d["k0"] = int(np.flatnonzero(d["th"] <= 0.2)[0])
    d["T"] = V.vendor_terms(d["x"], d["th"], d["k0"], 8.0)
    d["ref_w"] = savgol_filter(d["th"], 301, 3, deriv=1, delta=1 / FS)
    d["ref_v"] = savgol_filter(d["x"], 301, 3, deriv=1, delta=1 / FS)
    d["u_hp"] = filtfilt(B_HI10, A_HI10, d["u"])
    d["th_hp1"] = filtfilt(B_HI1, A_HI1, d["th"])
    d["th_lp1"] = filtfilt(B_LO1, A_LO1, d["th"])
    return d


def dominant_hz(sig: np.ndarray) -> float:
    s = sig - sig.mean()
    f = np.fft.rfftfreq(len(s), 1 / FS)
    p = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    band = (f > 0.1) & (f < 20)
    return float(f[band][np.argmax(p[band])])


def section(d: dict, m: np.ndarray, label: str, applied_D: np.ndarray) -> dict:
    th, x, u = d["th"][m], d["x"][m], d["u"][m]
    return {
        "section": label, "from [s]": float(d["t"][m][0]), "to [s]": float(d["t"][m][-1]), "length [s]": float(m.sum() / FS),
        "angle mean [mrad]": 1e3 * th.mean(),
        "angle wobble std [mrad]": 1e3 * th.std(),
        "angle RMS about 0 [mrad]": 1e3 * rms(th),
        "angle peak |dev from mean| [mrad]": 1e3 * float(np.abs(th - th.mean()).max()),
        "angle peak-to-peak [counts]": int(round(np.ptp(th) / A_Q)),
        "angle fast wobble >1 Hz std [mrad]": 1e3 * float(d["th_hp1"][m].std()),
        "angle slow <1 Hz std [mrad]": 1e3 * float(d["th_lp1"][m].std()),
        "angle rate RMS [mrad/s]": 1e3 * rms(d["ref_w"][m]),
        "angle dominant freq [Hz]": dominant_hz(th),
        "cart mean [mm]": 1e3 * x.mean(), "cart std [mm]": 1e3 * x.std(), "cart peak-to-peak [mm]": 1e3 * float(np.ptp(x)),
        "cart velocity RMS [mm/s]": 1e3 * rms(d["ref_v"][m]),
        "cart dominant freq [Hz]": dominant_hz(x),
        "command std [V]": float(u.std()), "command peak |u| [V]": float(np.abs(u).max()),
        "command >10 Hz RMS [mV]": 1e3 * rms(d["u_hp"][m]),
        "command step RMS [mV/ms]": 1e3 * rms(np.diff(u)),
        "angle D term >10 Hz RMS [mV]": 1e3 * rms(filtfilt(B_HI10, A_HI10, applied_D)[m]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    d = load(RUN15)
    t, k0, u, est, c9 = d["t"], d["k0"], d["u"], d["est"], d["c9"]
    a = d["a"]
    print(f"run15: {len(t)} rows, {t[-1]:.3f} s, step {1e3 * np.diff(t).min():.3f}-{1e3 * np.diff(t).max():.3f} ms, "
          f"NaN {int(np.isnan(a).sum())}, obs_flag nonzero {int((a[:, 10] != 0).sum())}")
    en = d["th"] <= 0.2
    print(f"catch (enable) at {t[k0]:.3f} s; enable edges {int(np.abs(np.diff(en.astype(int))).sum())}; "
          f"started still: angle moved {np.ptp(d['th'][:1000]):.4f} rad in the first second")

    # switch from the command
    r = np.zeros(len(t))
    r[k0:] = u[k0:] - d["T"]["u"]
    on = np.abs(r) > 1e-6
    edges = np.flatnonzero(np.diff(on.astype(int))) + 1
    k_on, k_off = int(edges[0]), int(edges[1])
    sw = -1.8 * (est[:, 3] - c9)
    print(f"switch to observer at {t[k_on]:.3f} s ({t[k_on] - t[k0]:.1f} s after the catch), back to vendor at {t[k_off]:.3f} s "
          f"({t[k_off] - t[k_on]:.1f} s on the observer); edges found: {len(edges)}")
    print(f"  command - vendor law: while on, equals -1.8 (est4 - col 9) to {np.abs(r[on] - sw[on]).max():.2g} V; "
          f"while off (after the catch) |.| <= {np.abs(r[~on & (t > t[k0])]).max():.2g} V")

    rr = compare_trace(a)
    print(f"port test (command clipped to +-2.5 V): {'PASS' if rr['pass'] else 'MISMATCH from row %s' % rr['first_bad']}, "
          f"max |live - Python| {np.array2string(rr['max_diff'], precision=2)}, sign ties {len(rr['ties'])}")

    # the angle D term actually applied
    D_vendor = np.zeros(len(t))
    D_vendor[k0:] = d["T"]["D_th"]
    applied = D_vendor + np.where(on, sw, 0.0)                  # observer: -1.8 est4 (+ copy - vendor filter mismatch)
    secs = {"vendor before": (t >= t[k0] + 3.0) & (t < t[k_on] - 0.5),
            "observer": (t >= t[k_on] + 1.0) & (t < t[k_off] - 0.5),
            "vendor after": (t >= t[k_off] + 1.0) & (t < t[-1] - 0.2)}
    rows = [section(d, m, f"run15 {k}", applied) for k, m in secs.items()]
    half = 0.5 * (t[k_on] + t[k_off])
    rows.append(section(d, (t >= t[k_on] + 1.0) & (t < half), "run15 observer, 1st half", applied))
    rows.append(section(d, (t >= half) & (t < t[k_off] - 0.5), "run15 observer, 2nd half", applied))
    for name, path in (("run14 vendor (shadow)", RUN14), ("run13 vendor", RUN13)):
        dd = load(path)
        Dv = np.zeros(len(dd["t"]))
        Dv[dd["k0"]:] = dd["T"]["D_th"]
        rows.append(section(dd, (dd["t"] > 6.0) & (dd["t"] < 29.8), name + ", 6-29.8 s", Dv))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "sections.csv", index=False)
    show = ["section", "length [s]", "angle mean [mrad]", "angle wobble std [mrad]", "angle peak |dev from mean| [mrad]",
            "angle peak-to-peak [counts]", "angle fast wobble >1 Hz std [mrad]", "angle slow <1 Hz std [mrad]",
            "angle rate RMS [mrad/s]", "angle dominant freq [Hz]"]
    print("\nANGLE\n", S[show].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    show = ["section", "cart mean [mm]", "cart std [mm]", "cart peak-to-peak [mm]", "cart velocity RMS [mm/s]", "cart dominant freq [Hz]",
            "command std [V]", "command peak |u| [V]", "command >10 Hz RMS [mV]", "command step RMS [mV/ms]", "angle D term >10 Hz RMS [mV]"]
    print("\nCART AND COMMAND\n", S[show].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # flips
    fl = []
    for name, k in (("to observer", k_on), ("back to vendor", k_off)):
        b = (t >= t[k] - 2.0) & (t < t[k])
        aft = (t >= t[k]) & (t < t[k] + 2.0)
        fl.append({"flip": name, "t [s]": float(t[k]), "switch output at the flip [V]": float(sw[k] if name == "to observer" else -sw[k - 1]),
                   "command jump at the flip [V]": float(u[k] - u[k - 1]),
                   "typical sample-to-sample |du| before [V]": float(np.median(np.abs(np.diff(u[b])))),
                   "angle peak |dev| 2 s before [mrad]": 1e3 * float(np.abs(d["th"][b] - d["th"][b].mean()).max()),
                   "angle peak |dev| 2 s after [mrad]": 1e3 * float(np.abs(d["th"][aft] - d["th"][b].mean()).max()),
                   "cart peak |dev| 2 s after [mm]": 1e3 * float(np.abs(d["x"][aft] - d["x"][b].mean()).max()),
                   "command >10 Hz RMS 2 s before [mV]": 1e3 * rms(d["u_hp"][b]),
                   "command >10 Hz RMS 2 s after [mV]": 1e3 * rms(d["u_hp"][aft])})
    F = pd.DataFrame(fl)
    F.to_csv(OUT / "flips.csv", index=False)
    print("\nFLIPS\n", F.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # estimates in each section
    er = []
    for k, m in secs.items():
        er.append({"section": k,
                   "est4 err vs SG [mrad/s]": 1e3 * rms((est[:, 3] - d["ref_w"])[m]),
                   "est4 >10 Hz [mrad/s]": 1e3 * rms(filtfilt(B_HI10, A_HI10, est[:, 3])[m]),
                   "vendor-style rate err vs SG [mrad/s]": 1e3 * rms((c9 - d["ref_w"])[m]),
                   "vendor-style >10 Hz [mrad/s]": 1e3 * rms(filtfilt(B_HI10, A_HI10, c9)[m]),
                   "angle residual est3 - angle, mean [mrad]": 1e3 * float(np.mean((est[:, 2] - d["th"])[m]))})
    E = pd.DataFrame(er)
    E.to_csv(OUT / "estimates.csv", index=False)
    print("\nESTIMATES\n", E.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # figure
    fig, ax = plt.subplots(4, 1, figsize=(14, 11), sharex=False)
    m = t > t[k0] + 0.5
    for q in ax[:3]:
        q.axvspan(t[k_on], t[k_off], color="#4a3aa7", alpha=0.08, label="observer in the angle D path")
    ax[0].plot(t[m], 1e3 * d["th"][m], lw=0.6, color="k")
    ax[0].set_ylabel("angle from upright [mrad]"); ax[0].set_ylim(-40, 40); ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title("run15: vendor controller, angle D path switched to the frozen E observer (shaded), 2 Dec 2026")
    ax[1].plot(t[m], 1e3 * d["x"][m], lw=0.8, color="#1baf7a"); ax[1].set_ylabel("cart [mm]")
    ax[2].plot(t[m], u[m], lw=0.4, color="#eb6834"); ax[2].set_ylabel("command [V]"); ax[2].set_ylim(-1, 1)
    ax[2].set_xlabel("time [s]")
    for q in ax[:3]:
        q.grid(alpha=0.3)
    z1 = (t >= t[k_on] - 3.0) & (t < t[k_on] + 3.0)
    ax[3].plot(t[z1] - t[k_on], u[z1], lw=0.5, color="#eb6834", label="command, +-3 s around the flip to the observer")
    ax[3].plot(t[z1] - t[k_on], 10 * d["th"][z1], lw=0.8, color="k", label="angle x 10 [rad]")
    ax[3].axvline(0, color="#4a3aa7"); ax[3].set_xlabel("time from the flip [s]"); ax[3].legend(fontsize=8); ax[3].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "balance_obs.png", dpi=120); plt.close()
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
