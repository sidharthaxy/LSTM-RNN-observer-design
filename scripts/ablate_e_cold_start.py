#!/usr/bin/env python3
"""
Phase 2 Ablation & Sensitivity Sweep for Approach E cold-start gain scheduling.

Evaluates Candidate 1 (trace-based), Candidate 2 (dimensionless information-ratio),
continuous vs cl_min_windows-gated s_r, Ioannou-Sun regressor normalization, and
weak-direction prior leakage across:
  - Training on run4_twotone_trial2
  - Real rig cold-start replays: run13_vendor_asis, run14_balance_shadow, run11_largeswing_trial2
    (both E and E-phys, online and online +3 s)
  - Shared benchmark S2 (seed 0): 0.1-2 s peak, steady RMSE, 0.5 s held-out NMSE

Also runs a +/-50% hyperparameter sensitivity check around the selected winning config.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from run_online_vs_frozen import (  # noqa: E402
    DT,
    ENABLE_BELOW,
    LATE,
    U_CLIP,
    bound_ratio,
    empty_memory,
    load_test,
    physical,
    set_learning,
)
from src.benchmark.models import make_observer, make_twin, twin_metrics  # noqa: E402
from src.benchmark.scenarios import STEADY_WINDOW, TRAINING, held_out_tests  # noqa: E402
from src.observers.hybrid_observer import HybridObserver  # noqa: E402
from src.rig.rig_data import as_dataset, calibration_from_metadata, convert, load_folder, load_metadata  # noqa: E402


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    inst_schedule: str = "none"
    gamma_inst_min: float = 0.0
    inst_schedule_power: float = 1.0
    inst_trace_tau_A: float = 10.0
    inst_trace_tau_U: float = 10.0
    inst_info_continuous: bool = False
    regressor_norm_nu: float = 0.0
    weak_prior_leakage: float = 0.0
    hold_coupling_in_actuated: bool = False
    gamma_inst: float = 20.0
    lambda_damp: float = 0.01


# Global worker state initialized once per worker process
_W_TRAIN: Dict[str, Any] = {}
_W_RUNS: Dict[str, Any] = {}
_W_S2: Any = None
_W_S2_TESTS: List[Any] = []


def _load_run14() -> Dict[str, Any]:
    folder = ROOT / "data" / "rig_2026-12-02"
    meta = load_metadata(folder)
    path = folder / "run14_balance_shadow.csv"
    header = path.open().readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    idx = [header.index(c) for c in ("time_s", "cart_pos", "pend_angle", "command_v")]
    raw = a[:, idx[1:]].copy()
    raw[:, 2] = np.clip(raw[:, 2], -U_CLIP, U_CLIP)
    meas, u = convert(raw, meta)
    t = a[:, idx[0]] - a[0, idx[0]]
    ref = np.column_stack([savgol_filter(meas[:, j], 301, 3, deriv=1, delta=DT) for j in range(2)])
    k_on = int(np.flatnonzero(a[:, idx[2]] <= ENABLE_BELOW)[0])
    windows = {"balancing 6-29.8 s": (t >= 6.0) & (t < 29.8)}
    return {"name": "run14_balance_shadow", "t": t, "meas": meas, "u": u, "ref": ref, "k_on": k_on, "windows": windows}


def _init_worker() -> None:
    global _W_TRAIN, _W_RUNS, _W_S2, _W_S2_TESTS
    meta, runs = load_folder(ROOT / "data" / "rig")
    d = as_dataset(next(r for r in runs if r.name == "run4_twotone_trial2"))
    wn = float(meta["pendulum_natural_frequency_rad_s"])
    cal = calibration_from_metadata(meta)
    if cal is not None:
        wn = cal["natural_frequency"]
    _W_TRAIN = {"data": d, "wn": wn, "cal": cal}
    _W_RUNS = {
        "run13": load_test("run13_vendor_asis"),
        "run14": _load_run14(),
        "run11": load_test("run11_largeswing_trial2"),
    }
    _W_S2 = TRAINING["S2"](0)
    _W_S2_TESTS = held_out_tests(_W_S2.params_final)


def _apply_spec(obs: HybridObserver, spec: CandidateSpec) -> None:
    obs.config.cold_start = True
    obs.config.inst_schedule = spec.inst_schedule  # type: ignore[assignment]
    obs.config.gamma_inst_min = spec.gamma_inst_min
    obs.config.inst_schedule_power = spec.inst_schedule_power
    obs.config.inst_trace_tau_A = spec.inst_trace_tau_A
    obs.config.inst_trace_tau_U = spec.inst_trace_tau_U
    obs.config.inst_info_continuous = spec.inst_info_continuous
    obs.config.regressor_norm_nu = spec.regressor_norm_nu
    obs.config.weak_prior_leakage = spec.weak_prior_leakage
    obs.config.hold_coupling_in_actuated = spec.hold_coupling_in_actuated
    if spec.gamma_inst != 20.0:
        obs.config.gamma_inst = obs.config.gamma_inst * (spec.gamma_inst / 20.0)
    obs.config.lambda_damp = spec.lambda_damp


def _replay_one(blob: bytes, D: Dict[str, Any], mode: str, win_key: str) -> Dict[str, Any]:
    obs: HybridObserver = pickle.loads(blob)
    set_learning(obs, False)
    meas, u, t, ref, k_on = D["meas"], D["u"], D["t"], D["ref"], D["k_on"]
    obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]), reset_weights=False)
    k_learn = k_on + (round(LATE / DT) if mode == "online +3 s" else 0)
    N = len(t)
    est = np.full((N, 4), np.nan)
    div = None
    theta_on = obs.theta.copy()
    mgl_on = obs.physical_parameters()["mgl"]
    max_b = 0.0
    for k in range(N):
        if k == k_on:
            theta_on = obs.theta.copy()
            mgl_on = obs.physical_parameters()["mgl"]
        if k == k_learn and mode != "frozen":
            empty_memory(obs)
            set_learning(obs, True)
        e = obs.update(meas[k], u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3 or not np.all(np.isfinite(obs.theta)):
            div = float(t[k])
            break
        est[k] = e
        if k >= k_on and (k - k_on) % 20 == 0:
            max_b = max(max_b, bound_ratio(obs))
    est = np.vstack([np.full((1, 4), np.nan), est[:-1]])
    m = D["windows"][win_key] & np.all(np.isfinite(est), axis=1)
    th_rmse = 1e3 * float(np.sqrt(np.mean((est[m, 3] - ref[m, 1]) ** 2))) if m.sum() >= 100 else np.nan
    drift = float(np.linalg.norm(obs.theta - theta_on) / max(float(np.linalg.norm(theta_on)), 1e-12))
    mgl_end = obs.physical_parameters()["mgl"]
    return {
        "diverged": div is not None,
        "th_rmse": th_rmse,
        "drift": drift,
        "max_bound": max_b,
        "mgl_rel_err": abs(mgl_end - mgl_on) / max(abs(mgl_on), 1e-12),
    }


def evaluate_spec(spec: CandidateSpec) -> Dict[str, Any]:
    t0 = time.time()
    d, wn, cal = _W_TRAIN["data"], _W_TRAIN["wn"], _W_TRAIN["cal"]
    obs_e = make_observer(
        "E", d, 0,
        gravity_scale=wn ** 2 if wn > 0 else None,
        constant_force=True, command_sign_force=True, inertia_leakage=1.0,
        inertia_margin=0.02, change_detection=False,
        coupling_from_pendulum=True, learn_gravity_scale=True, calibration=cal,
    )
    assert isinstance(obs_e, HybridObserver)
    _apply_spec(obs_e, spec)
    obs_e.reset(np.array([d.meas[0, 0], 0.0, d.meas[0, 1], 0.0]))
    train_div = False
    for k in range(len(d.t)):
        est = obs_e.update(d.meas[k], d.u[k], DT)
        if not np.all(np.isfinite(est)) or np.abs(est).max() > 1e3:
            train_div = True
            break
    pp_train = obs_e.physical_parameters()
    blob_e = pickle.dumps(obs_e)
    obs_ep = pickle.loads(blob_e)
    obs_ep.theta = physical(obs_ep.theta)
    blob_ep = pickle.dumps(obs_ep)

    # Rig cold-start cases (8 key replays covering balancing + large swing, online & +3s, E & E-phys)
    rig_cases = [
        ("E", blob_e, "run13", "online", "balancing 6-29.8 s"),
        ("E", blob_e, "run13", "online +3 s", "balancing 6-29.8 s"),
        ("E-phys", blob_ep, "run13", "online", "balancing 6-29.8 s"),
        ("E-phys", blob_ep, "run13", "online +3 s", "balancing 6-29.8 s"),
        ("E", blob_e, "run14", "online +3 s", "balancing 6-29.8 s"),
        ("E", blob_e, "run11", "online", "from release + 1 s"),
        ("E-phys", blob_ep, "run11", "online +3 s", "from release + 1 s"),
    ]
    res_rig = [_replay_one(b, _W_RUNS[r], m, wk) for _, b, r, m, wk in rig_cases]
    # Frozen references for run13 and run11
    fr_13 = _replay_one(blob_e, _W_RUNS["run13"], "frozen", "balancing 6-29.8 s")["th_rmse"]
    fr_11 = _replay_one(blob_e, _W_RUNS["run11"], "frozen", "from release + 1 s")["th_rmse"]

    n_div = sum(int(r["diverged"]) for r in res_rig)
    bal_rmses = [res_rig[i]["th_rmse"] for i in range(5)]
    sw_ratios = [res_rig[i]["th_rmse"] / fr_11 for i in range(5, 7)]
    bal_mgl_drifts = [res_rig[i]["mgl_rel_err"] for i in range(5)]
    max_bound_rig = max(r["max_bound"] for r in res_rig)

    # S2 simulation (seed 0)
    obs_s2 = make_observer("E", _W_S2, 0)
    assert isinstance(obs_s2, HybridObserver)
    _apply_spec(obs_s2, spec)
    obs_s2.reset(np.array([_W_S2.meas[0, 0], 0.0, _W_S2.meas[0, 1], 0.0]))
    N2 = len(_W_S2.t)
    vel2 = np.full((N2, 2), np.nan)
    s2_div = False
    for k in range(N2):
        e = obs_s2.update(_W_S2.meas[k], _W_S2.u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3:
            s2_div = True
            break
        vel2[k] = e[[1, 3]]
    err2 = vel2 - _W_S2.velocities
    t2 = _W_S2.t
    m_pk = (t2 >= 0.1) & (t2 < 2.0)
    m_tr = (t2 >= 0.1) & (t2 < 5.0)
    a_st, b_st = STEADY_WINDOW["S2"]
    m_st = (t2 >= a_st) & (t2 < b_st)
    s2_pk = float(np.nanmax(np.abs(err2[m_pk, 1])))
    s2_tr = float(np.sqrt(np.nanmean(err2[m_tr, 1] ** 2)))
    s2_st = float(np.sqrt(np.nanmean(err2[m_st, 1] ** 2)))
    if not s2_div:
        twin2 = make_twin(obs_s2)
        h_nmses = [twin_metrics(twin2, tst)["0.5 s NMSE theta"] for tst in _W_S2_TESTS]
        s2_ho_med = float(np.nanmedian(h_nmses))
    else:
        s2_ho_med = np.nan

    return {
        "name": spec.name,
        "schedule": spec.inst_schedule,
        "gamma_min": spec.gamma_inst_min,
        "gamma_inst_cfg": spec.gamma_inst,
        "lambda_damp": spec.lambda_damp,
        "hold_coupling": spec.hold_coupling_in_actuated,
        "q": spec.inst_schedule_power,
        "tau_A": spec.inst_trace_tau_A,
        "tau_U": spec.inst_trace_tau_U,
        "continuous": spec.inst_info_continuous,
        "nu_Y": spec.regressor_norm_nu,
        "weak_leak": spec.weak_prior_leakage,
        "train_div": train_div,
        "train_M+m": pp_train["M+m"],
        "train_I": pp_train["I+ml^2"],
        "train_mgl": pp_train["mgl"],
        "rig_diverged_cnt": n_div,
        "run13_fr_rmse": fr_13,
        "run11_fr_rmse": fr_11,
        "bal_max_rmse": float(np.nanmax(bal_rmses)),
        "bal_med_rmse": float(np.nanmedian(bal_rmses)),
        "sw_max_ratio": float(np.nanmax(sw_ratios)),
        "bal_max_mgl_drift": float(np.nanmax(bal_mgl_drifts)),
        "rig_max_bound": max_bound_rig,
        "s2_div": s2_div,
        "s2_peak_0.1_2": s2_pk,
        "s2_trans_rmse": s2_tr,
        "s2_steady_rmse": s2_st,
        "s2_ho_nmse_med": s2_ho_med,
        "seconds": time.time() - t0,
    }


def build_ablation_specs() -> List[CandidateSpec]:
    specs: List[CandidateSpec] = [CandidateSpec("baseline_none")]

    # Candidate 2: dimensionless info_ratio (primary)
    for cont in (False, True):
        for q in (1.0, 2.0):
            for gmin in (0.0, 0.25, 0.5, 1.0, 2.0):
                tag = f"c2_q{int(q)}_g{gmin:g}_{'cont' if cont else 'gate'}"
                specs.append(CandidateSpec(
                    tag, inst_schedule="info_ratio", gamma_inst_min=gmin,
                    inst_schedule_power=q, inst_info_continuous=cont,
                ))

    # Candidate 2 + Ioannou-Sun regressor normalization
    for cont in (False, True):
        for gmin in (0.5, 2.0):
            for nu in (1e-4, 1e-3, 1e-2):
                if cont and gmin == 2.0:
                    continue
                tag = f"c2_q1_g{gmin:g}_{'cont' if cont else 'gate'}_nu{nu:.0e}"
                specs.append(CandidateSpec(
                    tag, inst_schedule="info_ratio", gamma_inst_min=gmin,
                    inst_schedule_power=1.0, inst_info_continuous=cont, regressor_norm_nu=nu,
                ))

    # Candidate 2 + weak-direction prior leakage
    for sw in (0.05, 0.2):
        specs.append(CandidateSpec(
            f"c2_q1_g0.5_gate_wleak{sw:g}", inst_schedule="info_ratio", gamma_inst_min=0.5,
            inst_schedule_power=1.0, inst_info_continuous=False, weak_prior_leakage=sw,
        ))
        specs.append(CandidateSpec(
            f"c2_q1_g0_cont_wleak{sw:g}", inst_schedule="info_ratio", gamma_inst_min=0.0,
            inst_schedule_power=1.0, inst_info_continuous=True, weak_prior_leakage=sw,
        ))

    # Candidate 1: trace-based across 3 orders of magnitude around typical tr(Omega)
    for tau in (0.5, 5.0, 50.0, 500.0):
        for gmin in (0.0, 0.5, 2.0):
            specs.append(CandidateSpec(
                f"c1_tau{tau:g}_g{gmin:g}_gate", inst_schedule="trace", gamma_inst_min=gmin,
                inst_trace_tau_A=tau, inst_trace_tau_U=tau, inst_info_continuous=False,
            ))
    for tau in (5.0, 50.0, 500.0):
        specs.append(CandidateSpec(
            f"c1_tau{tau:g}_g0_cont", inst_schedule="trace", gamma_inst_min=0.0,
            inst_trace_tau_A=tau, inst_trace_tau_U=tau, inst_info_continuous=True,
        ))
    return specs


def build_sensitivity_specs(win: CandidateSpec) -> List[CandidateSpec]:
    """+-50% hyperparameter sensitivity around the selected winning configuration."""
    out: List[CandidateSpec] = [replace(win, name="winner_nominal")]
    gmin = win.gamma_inst_min
    for fac, lab in ((0.5, "-50%"), (1.5, "+50%")):
        if gmin > 0:
            out.append(replace(win, name=f"sens_gmin_{lab}", gamma_inst_min=gmin * fac))
        if win.inst_schedule == "info_ratio":
            out.append(replace(win, name=f"sens_q_{lab}", inst_schedule_power=win.inst_schedule_power * fac))
        else:
            out.append(replace(
                win,
                name=f"sens_tau_{lab}",
                inst_trace_tau_A=win.inst_trace_tau_A * fac,
                inst_trace_tau_U=win.inst_trace_tau_U * fac,
            ))
        out.append(replace(win, name=f"sens_gamma_inst_{lab}", gamma_inst=win.gamma_inst * fac))
        out.append(replace(win, name=f"sens_lambda_{lab}", lambda_damp=win.lambda_damp * fac))
        if win.regressor_norm_nu > 0:
            out.append(replace(win, name=f"sens_nu_{lab}", regressor_norm_nu=win.regressor_norm_nu * fac))
    if gmin == 0.0:
        out.append(replace(win, name="sens_gmin_0.25", gamma_inst_min=0.25))
        out.append(replace(win, name="sens_gmin_0.5", gamma_inst_min=0.5))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--sensitivity", action="store_true",
                    help="Run +-50% sensitivity sweep around winning Candidate 2 + hold_coupling config.")
    args = ap.parse_args()

    out_dir = ROOT / "results" / "cold_start_fix"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.sensitivity:
        winner = CandidateSpec(
            "winner_c2_q1_g0_hold",
            inst_schedule="info_ratio",
            gamma_inst_min=0.0,
            inst_schedule_power=1.0,
            inst_info_continuous=False,
            hold_coupling_in_actuated=True,
        )
        specs = build_sensitivity_specs(winner)
        csv_name = "sensitivity_results.csv"
    else:
        specs = build_ablation_specs()
        csv_name = "ablation_results.csv"

    print(f"Running Phase 2 {'sensitivity' if args.sensitivity else 'ablation'} across {len(specs)} configurations on {args.workers} workers...", flush=True)
    t0 = time.time()
    order = {s.name: i for i, s in enumerate(specs)}
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(args.workers, initializer=_init_worker) as ex:
        futs = {ex.submit(evaluate_spec, s): s.name for s in specs}
        for done_idx, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            rows.append(row)
            rows_sorted = sorted(rows, key=lambda r: order[r["name"]])
            pd.DataFrame(rows_sorted).to_csv(out_dir / csv_name, index=False)
            print(
                f"[{done_idx:2d}/{len(specs)}] {row['name']:32s} div={row['rig_diverged_cnt']} "
                f"bal_max={row['bal_max_rmse']:.1f} sw_rat={row['sw_max_ratio']:.3f} "
                f"mgl_dr={row['bal_max_mgl_drift']:.3f} s2_pk={row['s2_peak_0.1_2']:.3f} "
                f"s2_st={row['s2_steady_rmse']:.4f} ({row['seconds']:.1f}s)",
                flush=True,
            )
    df = pd.DataFrame(sorted(rows, key=lambda r: order[r["name"]]))
    df.to_csv(out_dir / csv_name, index=False)
    print(f"{'Sensitivity' if args.sensitivity else 'Ablation'} finished in {time.time() - t0:.1f} s", flush=True)

    cols = [
        "name", "rig_diverged_cnt", "bal_max_rmse", "sw_max_ratio", "bal_max_mgl_drift",
        "s2_peak_0.1_2", "s2_steady_rmse", "s2_ho_nmse_med", "train_mgl", "rig_max_bound",
    ]
    print("\n=== SUMMARY ===")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
