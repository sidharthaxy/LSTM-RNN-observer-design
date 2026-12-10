#!/usr/bin/env python3
"""
Phase 3 Full Zero-Regression Verification Matrix for the Approach E Cold-Start Fix.

Runs Suites 1-5 under results/cold_start_fix/suites/ for the updated default E
(and E-phys) and produces side-by-side Before vs. After comparisons against
the archived baseline result tables:
  Suite 1: Online vs. frozen rig replays (run13-16 balancing + 5 clean 1 Dec swings)
  Suite 2: 6 Nov rig identification & held-out prediction (via run_rig_evaluation.py)
  Suite 3: 3 Dec swing-up training & closed-loop balancing sim
  Suite 4: Untrained balancing shadow replay & closed-loop balancing study
  Suite 5: Shared simulation benchmark (S1-S3 x 5 seeds x cold/warm + H1-H4 + S2 0.1-2s peak)
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.benchmark.models import make_observer  # noqa: E402
from src.benchmark.scenarios import STEADY_WINDOW, TRAINING  # noqa: E402
from src.observers.hybrid_observer import HybridObserver  # noqa: E402
from src.rig.rig_data import convert, load_metadata  # noqa: E402

OUT_ROOT = ROOT / "results" / "cold_start_fix" / "suites"

# Suites 1-4 run the experiment scripts' default E: the hook turns the cold-start fix on for every E
# built here, in the worker processes (re-imported as __mp_main__) and in the suite-2 subprocess.
HOOK = ROOT / "scripts" / "e_cold_start_on"
sys.path.insert(0, str(HOOK))
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(HOOK), os.environ.get("PYTHONPATH", "")) if p)
import sitecustomize as _e_cold_start_on  # noqa: E402,F401


# ------------------------------------------------------------------ Suite 1
def _load_rig2_bal(name: str) -> Dict[str, Any]:
    import run_online_vs_frozen as rof

    folder = ROOT / "data" / "rig_2026-12-02"
    meta = load_metadata(folder)
    path = folder / f"{name}.csv"
    header = path.open().readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    idx = [header.index(c) for c in ("time_s", "cart_pos", "pend_angle", "command_v")]
    raw = a[:, idx[1:]].copy()
    raw[:, 2] = np.clip(raw[:, 2], -rof.U_CLIP, rof.U_CLIP)
    meas, u = convert(raw, meta)
    t = a[:, idx[0]] - a[0, idx[0]]
    ref = np.column_stack([savgol_filter(meas[:, j], 301, 3, deriv=1, delta=rof.DT) for j in range(2)])
    k_on = int(np.flatnonzero(a[:, idx[2]] <= rof.ENABLE_BELOW)[0])
    # Match run13 window when run ends >= 29.8s, otherwise use t_on + 1 s .. end - 0.2 s
    t_end = float(t[-1])
    if t_end >= 29.8 and t[k_on] < 6.0:
        w_main = (t >= 6.0) & (t < 29.8)
    else:
        w_main = (t >= float(t[k_on]) + 1.0) & (t < t_end - 0.2)
    return {
        "name": name,
        "t": t,
        "meas": meas,
        "u": u,
        "ref": ref,
        "k_on": k_on,
        "windows": {"balancing 6-29.8 s": w_main, "late 20-29.8 s": (t >= 20.0) & (t < min(29.8, t_end - 0.2))},
    }


def _replay_bal2(args: Tuple[str, str, str, bytes]) -> Dict[str, Any]:
    import run_online_vs_frozen as rof
    import analysis_common as ac

    model, run_name, mode, blob = args
    D = _load_rig2_bal(run_name)
    obs = pickle.loads(blob)
    t, meas, u, ref, k_on = D["t"], D["meas"], D["u"], D["ref"], D["k_on"]
    rof.set_learning(obs, False)
    rof.reset_keeping_memory(obs, np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]))
    k_learn = k_on + (round(rof.LATE / rof.DT) if mode == "online +3 s" else 0)
    est = np.full((len(t), 4), np.nan)
    div = np.nan
    max_b = 0.0
    max_d = 0.0
    th_start = obs.theta.copy()
    for k in range(len(t)):
        if k == k_on:
            th_start = obs.theta.copy()
        if k == k_learn and mode != "frozen":
            if "memory kept" not in mode:
                rof.empty_memory(obs)
            rof.set_learning(obs, True)
        e = obs.update(meas[k], u[k], rof.DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3 or not np.all(np.isfinite(obs.theta)):
            div = float(t[k])
            break
        est[k] = e
        if k >= k_on and (k - k_on) % 20 == 0:
            max_b = max(max_b, rof.bound_ratio(obs))
            max_d = max(max_d, float(np.linalg.norm(obs.theta - th_start) / max(float(np.linalg.norm(th_start)), 1e-12)))
    est = np.vstack([np.full((1, 4), np.nan), est[:-1]])
    m = D["windows"]["balancing 6-29.8 s"] & np.all(np.isfinite(est), axis=1)
    th_rmse = 1e3 * ac.rms(est[m, 3] - ref[m, 1]) if m.sum() >= 100 else np.nan
    m_late = D["windows"]["late 20-29.8 s"] & np.all(np.isfinite(est), axis=1)
    th_late = 1e3 * ac.rms(est[m_late, 3] - ref[m_late, 1]) if m_late.sum() >= 100 else np.nan
    pp = rof.phys(obs)
    return {
        "model": model,
        "run": run_name,
        "mode": mode,
        "learning from [s]": np.nan if mode == "frozen" else float(t[k_learn]),
        "diverged at [s]": div,
        "th_dot RMSE [mrad/s], balancing 6-29.8 s": th_rmse,
        "th_dot RMSE [mrad/s], late 20-29.8 s": th_late,
        "max drift (rel.)": max_d,
        "max bound ratio": max_b,
        "bound hit": max_b >= 0.99,
        "M+m end": pp["M+m"],
        "ml end": pp["ml"],
        "I+ml^2 end": pp["I+ml^2"],
        "mgl end": pp["mgl"],
    }


def run_suite1(workers: int) -> None:
    import run_online_vs_frozen as rof

    out = OUT_ROOT / "suite1"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[Suite 1] Training E on run4_twotone_trial2 & running online vs frozen replays...", flush=True)
    _, be, _ = rof.train("E")
    ep = pickle.loads(be)
    ep.theta = rof.physical(ep.theta)
    bep = pickle.dumps(ep)
    blobs = {"E": be, "E-phys": bep}

    # Standard Suite 1 runs from run_online_vs_frozen (run13 + 5 swings)
    std_runs = [rof.VENDOR] + list(rof.SWING)
    std_jobs = [(m, r, md, blobs[m]) for r in std_runs for m in ("E", "E-phys") for md in rof.MODES]
    # Extra balancing runs from rig_2026-12-02 (run14, run15, run16)
    rig2_runs = ["run14_balance_shadow", "run15_balance_obs", "run16_balance_obs"]
    rig2_jobs = [(m, r, md, blobs[m]) for r in rig2_runs for m in ("E", "E-phys") for md in rof.MODES]

    with ProcessPoolExecutor(workers) as ex:
        raw_std = list(ex.map(rof.replay, std_jobs))
    std_rows = [r["row"] if isinstance(r, dict) and "row" in r else r for r in raw_std]
    df_std = pd.DataFrame(std_rows)
    df_std.to_csv(out / "online_vs_frozen_after.csv", index=False)

    with ProcessPoolExecutor(workers) as ex:
        rig2_rows = list(ex.map(_replay_bal2, rig2_jobs))
    df_rig2 = pd.DataFrame(rig2_rows)
    df_rig2.to_csv(out / "balancing_rig2_after.csv", index=False)

    n_div_std = df_std["diverged at [s]"].notna().sum() if "diverged at [s]" in df_std else 0
    n_div_rig2 = df_rig2["diverged at [s]"].notna().sum() if "diverged at [s]" in df_rig2 else 0
    print(f"[Suite 1] Done in {time.time() - t0:.1f}s | div std={n_div_std}/{len(df_std)}, rig2={n_div_rig2}/{len(df_rig2)}", flush=True)


# ------------------------------------------------------------------ Suite 2
def run_suite2(workers: int) -> None:
    out = OUT_ROOT / "suite2"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[Suite 2] Running 6 Nov rig evaluation for E...", flush=True)
    cmd = [
        sys.executable,
        str(ROOT / "experiments" / "run_rig_evaluation.py"),
        "--models", "E",
        "--workers", str(workers),
        "--no-plots",
        "--out", str(out),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    print(f"[Suite 2] Done in {time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ Suite 3
def run_suite3(workers: int) -> None:
    import run_swingup_training as rst

    out = OUT_ROOT / "suite3"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[Suite 3] Running 3 Dec swing-up training & closed-loop sims for E / E-phys...", flush=True)
    recs = rst.recordings()
    sources = ["two-tone"] + recs
    jobs = [("E", s, 0) for s in sources]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(rst.train_job, jobs))
    tr_df = pd.DataFrame([r["row"] for r in res])
    ho_df = pd.DataFrame([h for r in res for h in r["heldout"]])
    ts_df = pd.DataFrame([h for r in res for h in r["shadow"]])

    frozen = [(name, f"trained on {r['row']['trained on']}", r["row"]["seed"], blob)
              for r in res for name, blob in r["blobs"].items()]
    cjobs = [(n, k, s, npv, mode, b, mir)
             for n, k, s, b in frozen
             for npv in (8.0, 11.0)
             for mode in ("from the catch", "switched in at +10 s")
             for mir in (False, True)]
    kicks = tuple(zip(rst.TAP_SIM, [tp["rate step [rad/s]"] for tp in rst.taps(rst.NUDGE)]))
    tjobs = [(n, k, s, 8.0, "switched in at +10 s", b, mir, kicks)
             for n, k, s, b in frozen for mir in (False, True)]

    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(rst.closed_loop_job, cjobs + tjobs))
    cl_df = pd.DataFrame(rows[:len(cjobs)])
    tc_df = pd.DataFrame(rows[len(cjobs):])

    tr_df.to_csv(out / "training.csv", index=False)
    ho_df.to_csv(out / "heldout.csv", index=False)
    ts_df.to_csv(out / "taps_shadow.csv", index=False)
    cl_df.to_csv(out / "closed_loop.csv", index=False)
    tc_df.to_csv(out / "taps_closed_loop.csv", index=False)
    txt = rst.summary(None, tr_df, ho_df, cl_df, ts_df, tc_df)
    (out / "summary.txt").write_text(txt + "\n")
    print(f"[Suite 3] Done in {time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ Suite 4
def run_suite4(workers: int) -> None:
    import run_untrained_balance as rub

    out = OUT_ROOT / "suite4"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[Suite 4] Running untrained balance replay, closed-loop & sensitivity for E / E-phys...", flush=True)
    _, blob_e, _ = rub.train("E")
    ep = pickle.loads(blob_e)
    ep.theta = rub.physical(ep.theta)
    trained = {"E": blob_e, "E-phys": pickle.dumps(ep)}
    seeds = range(5)

    rjobs: List[Any] = [(r, "E", k, s, None) for r in rub.RUNS for k in ("untrained (a)", "untrained (b)") for s in seeds]
    rjobs += [(r, m, "trained frozen", 0, trained[m]) for r in rub.RUNS for m in ("E", "E-phys")]
    with ProcessPoolExecutor(workers) as ex:
        rp_df = pd.DataFrame(list(ex.map(rub.replay_job, rjobs)))

    cjobs: List[Any] = [("E", k, s, npv, mode, None)
                        for k in ("untrained (a)", "untrained (b)") for s in seeds
                        for npv in (8.0, 11.0)
                        for mode in ("from the catch", f"switched in at +{rub.SWITCH_IN:g} s")]
    cjobs += [(m, "trained frozen", 0, npv, mode, trained[m])
              for m in ("E", "E-phys") for npv in (8.0, 11.0)
              for mode in ("from the catch", f"switched in at +{rub.SWITCH_IN:g} s")]
    with ProcessPoolExecutor(workers) as ex:
        cl_df = pd.DataFrame(list(ex.map(rub.closed_loop_job, cjobs)))

    sjobs = [(m, k, 0, npv, f"switched in at +{ts:g} s", trained.get(m))
             for m, k in (("E", "untrained (b)"), ("E-phys", "trained frozen"))
             for npv in (8.0, 9.0, 10.0, 11.0)
             for ts in rub.SENS_SWITCH]
    with ProcessPoolExecutor(workers) as ex:
        se_df = pd.DataFrame(list(ex.map(rub.closed_loop_job, sjobs)))

    rp_df.to_csv(out / "replay.csv", index=False)
    cl_df.to_csv(out / "closed_loop.csv", index=False)
    se_df.to_csv(out / "sensitivity.csv", index=False)
    (out / "summary.txt").write_text(rub.summary(rp_df, cl_df, se_df) + "\n")
    n_div = rp_df["diverged at [s]"].notna().sum() if "diverged at [s]" in rp_df else 0
    print(f"[Suite 4] Done in {time.time() - t0:.1f}s | replay div={n_div}/{len(rp_df)}", flush=True)


# ------------------------------------------------------------------ Suite 5
def _s2_peak_job(args: Tuple[int, bool]) -> Dict[str, Any]:
    seed, after = args
    data = TRAINING["S2"](seed)
    obs = make_observer("E", data, seed)
    assert isinstance(obs, HybridObserver)
    obs.config.cold_start = after                           # before: main's E
    obs.reset(np.array([data.meas[0, 0], 0.0, data.meas[0, 1], 0.0]))
    N = len(data.t)
    vel = np.full((N, 2), np.nan)
    for k in range(N):
        vel[k] = obs.update(data.meas[k], data.u[k], 0.001)[[1, 3]]
    err = vel - data.velocities
    t = data.t
    m_pk = (t >= 0.1) & (t < 2.0)
    m_tr = (t >= 0.1) & (t < 5.0)
    a, b = STEADY_WINDOW["S2"]
    m_st = (t >= a) & (t < b)
    return {
        "variant": "after" if after else "before",
        "seed": seed,
        "peak_0.1_2": float(np.max(np.abs(err[m_pk, 1]))),
        "trans_0.1_5": float(np.sqrt(np.mean(err[m_tr, 1] ** 2))),
        "steady_rmse": float(np.sqrt(np.mean(err[m_st, 1] ** 2))),
    }


def run_suite5(workers: int) -> None:
    import run_shared_benchmark as rsb

    out = OUT_ROOT / "suite5"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[Suite 5] Running shared benchmark (S1-S3 x 5 seeds x cold/warm + H1-H4 + S2 0.1-2s peak) for E...", flush=True)
    jobs = [(scen, "E", seed, warm) for warm in (False, True) for scen in ("S1", "S2", "S3") for seed in range(5)]
    with ProcessPoolExecutor(workers) as ex:
        nested = list(ex.map(rsb.job, jobs))
    rows = [r for sub in nested for r in sub]
    runs = pd.DataFrame([r for r in rows if "test" not in r])
    twins = pd.DataFrame([r for r in rows if "test" in r])
    runs.to_csv(out / "velocity_runs.csv", index=False)
    twins.to_csv(out / "held_out_twins.csv", index=False)
    cold = runs[~runs["warm start"]]
    rsb._med_lo_hi(cold, ["scenario", "model"], rsb.VEL_COLS).to_csv(out / "velocity_summary.csv")
    rsb._med_lo_hi(twins, ["scenario", "model"], list(rsb.TWIN_METRICS)).to_csv(out / "held_out_summary.csv")
    rsb.warm_summary(runs).to_csv(out / "warm_start_summary.csv")

    # S2 0.1-2s peak comparison across 5 seeds
    with ProcessPoolExecutor(workers) as ex:
        s2_rows = list(ex.map(_s2_peak_job, [(s, aft) for aft in (False, True) for s in range(5)]))
    pd.DataFrame(s2_rows).to_csv(out / "s2_startup_peak.csv", index=False)
    print(f"[Suite 5] Done in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=("all", "rest", "1", "2", "3", "4", "5"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.suite == "all":
        order = ["1", "2", "3", "4", "5"]
    elif args.suite == "rest":
        order = ["2", "3", "4", "5"]
    else:
        order = [args.suite]
    runners = {"1": run_suite1, "2": run_suite2, "3": run_suite3, "4": run_suite4, "5": run_suite5}
    for k in order:
        runners[k](args.workers)


if __name__ == "__main__":
    main()
