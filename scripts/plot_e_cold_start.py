#!/usr/bin/env python3
"""
Phase 4 Figures for Approach E Cold-Start Fix.

Generates:
  1. results/cold_start_fix/figures/fig24_before_after_online_vs_frozen.png
     Updated Fig. 24: Before vs. After E and E-phys across balancing (run13, run14)
     and the 5 clean 1 Dec swing runs (frozen, online, online +3 s, memory kept).
  2. results/cold_start_fix/figures/cold_start_trajectories.png
     100 Hz telemetry comparing Before vs. After (gamma_eff,A/U, s_r(Omega_r),
     and physical parameter trajectories M+m, I+ml^2, mgl, ml) on:
       - run13_vendor_asis (online cold start)
       - run11_largeswing_trial2 (online cold start)
       - S2 shared benchmark (seed 0)
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import run_online_vs_frozen as rof  # noqa: E402
from src.benchmark.models import make_observer  # noqa: E402
from src.benchmark.scenarios import TRAINING  # noqa: E402
from src.observers.hybrid_observer import HybridObserver  # noqa: E402


FIG_DIR = ROOT / "results" / "cold_start_fix" / "figures"


def _trace_run(blob: bytes, D: Dict[str, Any], k_learn: int, max_t: float | None = None, cold: bool = True) -> pd.DataFrame:
    obs: HybridObserver = pickle.loads(blob)
    rof.set_learning(obs, False)
    rof.reset_keeping_memory(obs, np.array([D["meas"][0, 0], 0.0, D["meas"][0, 1], 0.0]))
    if cold:
        obs.reset(np.array([D["meas"][0, 0], 0.0, D["meas"][0, 1], 0.0]), reset_weights=False)
    t, meas, u = D["t"], D["meas"], D["u"]
    rows: List[Dict[str, Any]] = []
    for k in range(len(t)):
        if max_t is not None and float(t[k]) > max_t:
            break
        if cold and k == k_learn:
            rof.empty_memory(obs)
            rof.set_learning(obs, True)
        e = obs.update(meas[k], u[k], rof.DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3 or not np.all(np.isfinite(obs.theta)):
            break
        if k % 10 == 0:
            sr = obs.information_ratios()
            ge = obs.effective_gamma_inst()
            pp = obs.physical_parameters()
            rows.append({
                "t": float(t[k]),
                "s_A": sr.get("actuated", 0.0),
                "s_U": sr.get("row 1 (normalized)", 0.0),
                "gamma_A": ge.get("actuated", 0.0),
                "gamma_U": ge.get("row 1 (normalized)", 0.0),
                "M+m": pp["M+m"],
                "ml": pp["ml"],
                "I+ml^2": pp["I+ml^2"],
                "mgl": pp["mgl"],
            })
    return pd.DataFrame(rows)


def _trace_s2(after: bool) -> pd.DataFrame:
    data = TRAINING["S2"](0)
    obs = make_observer("E", data, 0)
    assert isinstance(obs, HybridObserver)
    if not after:
        obs.config.inst_schedule = "none"
        obs.config.hold_coupling_in_actuated = False
    obs.reset(np.array([data.meas[0, 0], 0.0, data.meas[0, 1], 0.0]))
    rows: List[Dict[str, Any]] = []
    for k in range(len(data.t)):
        e = obs.update(data.meas[k], data.u[k], 0.001)
        if k % 10 == 0:
            sr = obs.information_ratios()
            ge = obs.effective_gamma_inst()
            pp = obs.physical_parameters()
            err_th_dot = float(e[3] - data.velocities[k, 1])
            rows.append({
                "t": float(data.t[k]),
                "s_A": sr.get("actuated", 0.0),
                "s_U": sr.get("row 1 (normalized)", 0.0),
                "gamma_A": ge.get("actuated", 0.0),
                "gamma_U": ge.get("row 1 (normalized)", 0.0),
                "M+m": pp["M+m"],
                "ml": pp["ml"],
                "I+ml^2": pp["I+ml^2"],
                "mgl": pp["mgl"],
                "err_th_dot": err_th_dot,
            })
    return pd.DataFrame(rows)


def plot_fig24() -> None:
    bef_path = ROOT / "results" / "rig_2026-12-01" / "online_vs_frozen" / "all_rows.csv"
    aft_std_path = ROOT / "results" / "cold_start_fix" / "suites" / "suite1" / "online_vs_frozen_after.csv"
    aft_rig2_path = ROOT / "results" / "cold_start_fix" / "suites" / "suite1" / "balancing_rig2_after.csv"
    if not (bef_path.exists() and aft_std_path.exists()):
        print("Suite 1 CSVs missing; skipping fig24.", flush=True)
        return

    bef = pd.read_csv(bef_path)
    aft = pd.read_csv(aft_std_path)
    aft_r2 = pd.read_csv(aft_rig2_path) if aft_rig2_path.exists() else pd.DataFrame()

    modes = ["frozen", "online", "online +3 s", "online, memory kept"]
    short_modes = ["Frozen", "Online\n(cold)", "Online +3s\n(cold)", "Online\n(warm)"]
    colors = {"Before (E)": "#d62728", "After (E)": "#1f77b4", "After (E-phys)": "#2ca02c"}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Vendor balancing (run13_vendor_asis)
    ax = axes[0]
    col_bal = "th_dot RMSE [mrad/s], balancing 6-29.8 s"
    x = np.arange(len(modes))
    w = 0.25
    for idx_s, (label, df_src, mdl) in enumerate([
        ("Before (E)", bef, "E"),
        ("After (E)", aft, "E"),
        ("After (E-phys)", aft, "E-phys"),
    ]):
        vals, div_flags = [], []
        for md in modes:
            sub = df_src[(df_src["run"] == "run13_vendor_asis") & (df_src["model"] == mdl) & (df_src["mode"] == md)]
            if len(sub) == 0:
                vals.append(np.nan)
                div_flags.append(False)
            else:
                r = sub.iloc[0]
                is_div = pd.notna(r["diverged at [s]"])
                div_flags.append(is_div)
                v = float(r[col_bal]) if pd.notna(r[col_bal]) else np.nan
                vals.append(min(v, 500.0) if np.isfinite(v) else (500.0 if is_div else np.nan))
        bars = ax.bar(x + (idx_s - 1) * w, vals, width=w, label=label, color=colors[label], alpha=0.88)
        for b, is_div in zip(bars, div_flags):
            if is_div:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, "DIV", ha="center", va="bottom",
                        fontsize=8, fontweight="bold", color="#b00020")
    ax.set_xticks(x)
    ax.set_xticklabels(short_modes)
    ax.set_ylim(0, 560)
    ax.set_ylabel(r"$\dot{\theta}$ RMSE [mrad/s]")
    ax.set_title("A. Vendor Balancing (run13)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: Dec 2 balancing runs (run14-16) After E & E-phys
    ax = axes[1]
    if len(aft_r2):
        r2_runs = ["run14_balance_shadow", "run15_balance_obs", "run16_balance_obs"]
        x2 = np.arange(len(modes))
        for rname in r2_runs:
            vals = []
            for md in modes:
                sub = aft_r2[(aft_r2["run"] == rname) & (aft_r2["model"] == "E") & (aft_r2["mode"] == md)]
                vals.append(float(sub.iloc[0][col_bal]) if len(sub) else np.nan)
            ax.plot(x2, vals, marker="o", linewidth=2, label=rname.replace("_balance_", " ").replace("_obs", "").replace("_shadow", ""))
        ax.set_xticks(x2)
        ax.set_xticklabels(short_modes)
        ax.set_ylim(0, 120)
        ax.set_ylabel(r"$\dot{\theta}$ RMSE [mrad/s]")
        ax.set_title("B. Rig Balancing Suite After Fix (E, run14-16)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # Panel C: 5 clean 1 Dec swing runs (median & range across 5 runs)
    ax = axes[2]
    col_sw = "th_dot RMSE [mrad/s], from release + 1 s"
    swing_runs = list(rof.SWING)
    for idx_s, (label, df_src, mdl) in enumerate([
        ("Before (E)", bef, "E"),
        ("After (E)", aft, "E"),
        ("After (E-phys)", aft, "E-phys"),
    ]):
        meds = []
        div_cnts = []
        for md in modes:
            sub = df_src[(df_src["run"].isin(swing_runs)) & (df_src["model"] == mdl) & (df_src["mode"] == md)]
            n_div = sub["diverged at [s]"].notna().sum() if len(sub) else 0
            div_cnts.append(n_div)
            med = sub[col_sw].median() if len(sub) and sub[col_sw].notna().any() else 500.0
            meds.append(min(med, 500.0))
        bars = ax.bar(x + (idx_s - 1) * w, meds, width=w, label=label, color=colors[label], alpha=0.88)
        for b, nd in zip(bars, div_cnts):
            if nd > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"DIV {nd}/5", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold", color="#b00020")
    ax.set_xticks(x)
    ax.set_xticklabels(short_modes)
    ax.set_ylim(0, 560)
    ax.set_ylabel(r"Median $\dot{\theta}$ RMSE [mrad/s]")
    ax.set_title("C. Clean 1 Dec Swing Runs (n=5 median)")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Approach E & E-phys Online vs. Frozen Replay (Before vs. After Cold-Start Fix)", fontsize=12)
    out_p = FIG_DIR / "fig24_before_after_online_vs_frozen.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def plot_trajectories() -> None:
    print("Recording Before/After trajectories for telemetry plot...", flush=True)
    _, be_after, _ = rof.train("E")
    from src.rig.rig_data import as_dataset, calibration_from_metadata, load_folder
    meta, runs = load_folder(ROOT / "data" / "rig")
    d4 = as_dataset(next(r for r in runs if r.name == "run4_twotone_trial2"))
    cal = calibration_from_metadata(meta)
    wn = float(meta["pendulum_natural_frequency_rad_s"]) if cal is None else cal["natural_frequency"]
    obs_b = make_observer("E", d4, 0, gravity_scale=wn**2, constant_force=True, command_sign_force=True,
                          inertia_leakage=1.0, inertia_margin=0.02, change_detection=False,
                          coupling_from_pendulum=True, learn_gravity_scale=True, calibration=cal)
    assert isinstance(obs_b, HybridObserver)
    obs_b.config.inst_schedule = "none"
    obs_b.config.hold_coupling_in_actuated = False
    obs_b.reset(np.array([d4.meas[0, 0], 0.0, d4.meas[0, 1], 0.0]))
    for k in range(len(d4.t)):
        obs_b.update(d4.meas[k], d4.u[k], rof.DT)
    be_before = pickle.dumps(obs_b)

    D13 = rof.load_test("run13_vendor_asis")
    D11 = rof.load_test("run11_largeswing_trial2")

    tr_13_bef = _trace_run(be_before, D13, D13["k_on"], max_t=15.0, cold=True)
    tr_13_aft = _trace_run(be_after, D13, D13["k_on"], max_t=15.0, cold=True)
    tr_11_bef = _trace_run(be_before, D11, D11["k_on"], max_t=15.0, cold=True)
    tr_11_aft = _trace_run(be_after, D11, D11["k_on"], max_t=15.0, cold=True)
    tr_s2_bef = _trace_s2(after=False)
    tr_s2_aft = _trace_s2(after=True)

    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), constrained_layout=True)

    # Row 0: s_r(t) and gamma_eff(t) after fix
    for col, (title, df_aft) in enumerate([
        ("run13 Balancing (online)", tr_13_aft),
        ("run11 Large Swing (online)", tr_11_aft),
        ("S2 Sim (cold seed 0)", tr_s2_aft),
    ]):
        ax = axes[0, col]
        ax.plot(df_aft["t"], df_aft["s_A"], label=r"$s_A(\Omega_A)$", color="#1f77b4")
        ax.plot(df_aft["t"], df_aft["s_U"], label=r"$s_U(\Omega_U)$", color="#ff7f0e")
        ax2 = ax.twinx()
        ax2.plot(df_aft["t"], df_aft["gamma_A"], "--", color="#1f77b4", alpha=0.65, label=r"$\gamma_{\mathrm{eff},A}$")
        ax2.plot(df_aft["t"], df_aft["gamma_U"], "--", color="#ff7f0e", alpha=0.65, label=r"$\gamma_{\mathrm{eff},U}$")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title)
        ax.set_ylabel("Information ratio $s_r$")
        ax2.set_ylabel(r"$\gamma_{\mathrm{eff},r}$")
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(loc="upper left", fontsize=8)
            ax2.legend(loc="upper right", fontsize=8)

    # Row 1: M+m and I+ml^2 (Before vs After)
    for col, (df_b, df_a) in enumerate([(tr_13_bef, tr_13_aft), (tr_11_bef, tr_11_aft), (tr_s2_bef, tr_s2_aft)]):
        ax = axes[1, col]
        ax.plot(df_b["t"], df_b["M+m"], color="#d62728", alpha=0.8, label="Before $M+m$")
        ax.plot(df_a["t"], df_a["M+m"], color="#1f77b4", label="After $M+m$")
        ax.set_ylabel(r"$M+m$ [kg]")
        ax.set_ylim(0, 6.0)
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=8)

    # Row 2: mgl and ml (or S2 err_th_dot)
    for col, (df_b, df_a) in enumerate([(tr_13_bef, tr_13_aft), (tr_11_bef, tr_11_aft), (tr_s2_bef, tr_s2_aft)]):
        ax = axes[2, col]
        ax.plot(df_b["t"], df_b["mgl"], color="#d62728", alpha=0.8, label="Before $mgl$")
        ax.plot(df_a["t"], df_a["mgl"], color="#2ca02c", label="After $mgl$")
        ax.set_ylabel(r"$mgl$ [N m]")
        ax.set_xlabel("Time [s]")
        ax.set_ylim(-0.2, 2.2)
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Cold-Start Gain Scheduling Telemetry & Parameter Stability (Before vs. After)", fontsize=12)
    out_p = FIG_DIR / "cold_start_trajectories.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig24()
    plot_trajectories()


if __name__ == "__main__":
    main()
