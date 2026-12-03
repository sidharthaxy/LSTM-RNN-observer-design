#!/usr/bin/env python3
"""
Phase 0 diagnostic script: 1 kHz logging of Approach E and E-phys cold-start failure
on vendor balancing (run13_vendor_asis, run14_balance_shadow) and worst-case 1 Dec
large swing (run11_largeswing_trial2), for `online` and `online +3 s` modes.
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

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
    train,
)
from src.observers.hybrid_observer import HybridObserver, damped_step  # noqa: E402
from src.rig.rig_data import convert, load_metadata  # noqa: E402


def load_run14() -> Dict[str, Any]:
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
    k_on = int(np.flatnonzero(a[:, idx[2]] <= ENABLE_BELOW)[0])
    return {"name": "run14_balance_shadow", "t": t, "meas": meas, "u": u, "k_on": k_on}


def inspect_stacks(obs: HybridObserver, phi: np.ndarray) -> Dict[str, float]:
    """Compute raw and active stack metrics (tr(Omega), tr(W_s)/p, lambda_min) without mutating stacks."""
    lam = obs.config.lambda_damp
    n_A = len(obs.stack_A)
    p_A = obs.cols_A.size
    if n_A > 0:
        Om_A = obs.stack_A.information_matrix()
        w_A = np.linalg.eigvalsh(Om_A)
        tr_Om_A = float(np.sum(w_A))
        lmin_A = max(float(w_A[0]), 0.0)
        ws_A = float(np.mean(w_A / (w_A + lam)))
    else:
        tr_Om_A = 0.0
        lmin_A = 0.0
        ws_A = 0.0

    u0 = obs.unact[0]
    n_U = len(u0.stack)
    p_U = 1 + u0.own.size
    if n_U > 0:
        R = u0.stack.data_matrix()
        T = obs._reduction(u0, phi)
        Om_U = T.T @ (R.T @ R) @ T
        w_U = np.linalg.eigvalsh(Om_U)
        tr_Om_U = float(np.sum(w_U))
        lmin_U = max(float(w_U[0]), 0.0)
        ws_U = float(np.mean(w_U / (w_U + lam)))
    else:
        tr_Om_U = 0.0
        lmin_U = 0.0
        ws_U = 0.0

    n_min = obs.config.cl_min_windows
    return {
        "n_A": n_A,
        "n_U": n_U,
        "p_A": p_A,
        "p_U": p_U,
        "tr_Om_A": tr_Om_A,
        "tr_Om_U": tr_Om_U,
        "lmin_Om_A": lmin_A,
        "lmin_Om_U": lmin_U,
        "ws_raw_A": ws_A,
        "ws_raw_U": ws_U,
        "ws_active_A": ws_A if n_A >= n_min else 0.0,
        "ws_active_U": ws_U if (n_U >= n_min and phi[u0.col_J] > 0.0) else 0.0,
    }


def step_diagnostics(obs: HybridObserver, y: np.ndarray, u_scalar: float) -> Dict[str, float]:
    """Compute pre-step instantaneous gradient norms and single-step update norms matching HybridObserver._euler_step."""
    cfg = obs.config
    u_arr = np.atleast_1d(np.asarray(u_scalar, dtype=np.float64))
    q_tilde = y - obs.q_hat
    e = q_tilde + obs.nu
    phi_hat, M, Y, gain, cache = obs._model_terms(u_arr)

    phi = obs.theta / obs.s
    grad_raw = obs.s * (Y.T @ e)
    grad = grad_raw.copy()
    if cfg.leakage > 0.0:
        grad = grad + (cfg.leakage / obs.gamma_inst()) * obs.leak_mask * (phi - obs.phi0)
    grad[obs.frozen] = 0.0

    cA = obs.cols_A
    u0 = obs.unact[0]
    own = u0.cols[u0.own]
    idx_U = np.concatenate(([u0.col_J], own))

    g_A_norm = float(np.linalg.norm(grad[cA]))
    g_U_norm = float(np.linalg.norm(grad[idx_U]))
    g_tot_norm = float(np.linalg.norm(grad))

    # Simulate W_w @ g as in _blended_update
    lam = cfg.lambda_damp
    obs._refresh_stacks()
    grad_w = grad.copy()
    if obs._A is not None:
        _, W_wA = damped_step(obs._A[0], obs._A[1], phi[cA], lam)
        grad_w[cA] = W_wA @ grad_w[cA]
    for u, cached in zip(obs.unact, obs._U):
        if cached is None or phi[u.col_J] <= 0.0:
            continue
        u_own = u.cols[u.own]
        idx = np.concatenate(([u.col_J], u_own))
        T = obs._reduction(u, phi)
        kappa = 1.0 / phi[u.col_J]
        sol = np.concatenate(([kappa], phi[u_own] * kappa))
        _, W_wU = damped_step(T.T @ cached[0] @ T, T.T @ cached[1], sol, lam)
        J = np.eye(sol.size) / kappa
        J[0, 0] = -1.0 / kappa ** 2
        J[1:, 0] = -sol[1:] / kappa ** 2
        grad_w[idx] = J @ W_wU @ np.linalg.solve(J, grad_w[idx])

    gamma_eff = obs.gamma_inst()
    step_inst_norm = float(DT * gamma_eff * np.linalg.norm(grad_w))
    step_inst_A = float(DT * gamma_eff * np.linalg.norm(grad_w[cA]))
    step_inst_U = float(DT * gamma_eff * np.linalg.norm(grad_w[idx_U]))

    stack_info = inspect_stacks(obs, phi)
    pp = obs.physical_parameters()
    dc = obs.theta[obs.model.layout.block_slice("Fc")]
    lam_M, _, _ = obs.model.min_inertia_eigenvalue(obs.theta, obs.rho_grid)

    return {
        **stack_info,
        "gamma_inst": gamma_eff,
        "grav_scale": obs.gravity_scale_now,
        "Y_F": float(np.linalg.norm(Y, ord="fro")),
        "e_norm": float(np.linalg.norm(e)),
        "e_0": float(e[0]),
        "e_1": float(e[1]),
        "q_tilde_0": float(q_tilde[0]),
        "q_tilde_1": float(q_tilde[1]),
        "g_A_norm": g_A_norm,
        "g_U_norm": g_U_norm,
        "g_tot_norm": g_tot_norm,
        "step_inst_norm": step_inst_norm,
        "step_inst_A": step_inst_A,
        "step_inst_U": step_inst_U,
        "bound_ratio": bound_ratio(obs),
        "lam_M_min": lam_M,
        "M_plus_m": pp["M+m"],
        "ml": pp["ml"],
        "I_plus_ml2": pp["I+ml^2"],
        "mgl": pp["mgl"],
        "b": pp["b"],
        "d": pp["d"],
        "dc_x": float(dc[0]),
        "dc_th": float(dc[1]),
        "f0": pp.get("f0", 0.0),
        "k_u": pp.get("k_u", 0.0),
        "q_hat_0": float(obs.q_hat[0]),
        "q_hat_1": float(obs.q_hat[1]),
        "qd_hat_0": float(obs.q_dot_hat[0]),
        "qd_hat_1": float(obs.q_dot_hat[1]),
        "phi_hat_0": float(phi_hat[0]) if np.all(np.isfinite(phi_hat)) else np.nan,
        "phi_hat_1": float(phi_hat[1]) if np.all(np.isfinite(phi_hat)) else np.nan,
    }


def run_trace(model_name: str, run_data: Dict[str, Any], mode: str, blob: bytes) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    t, meas, u, k_on = run_data["t"], run_data["meas"], run_data["u"], run_data["k_on"]
    obs: HybridObserver = pickle.loads(blob)
    set_learning(obs, False)
    obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]), reset_weights=False)

    k_learn = k_on + (round(LATE / DT) if mode == "online +3 s" else 0)
    rows: List[Dict[str, Any]] = []
    diverged_t = None
    diverged_k = None
    diverged_reason = None

    for k in range(len(t)):
        if k == k_learn:
            empty_memory(obs)
            set_learning(obs, True)

        if k >= k_learn:
            try:
                diag = step_diagnostics(obs, meas[k], float(u[k]))
            except Exception as exc:
                diverged_t = float(t[k])
                diverged_k = k
                diverged_reason = f"pre-step exception: {exc}"
                break
        else:
            diag = None

        est = obs.update(meas[k], u[k], DT)

        if diag is not None:
            diag["k"] = k
            diag["t"] = float(t[k])
            diag["t_since_learn"] = float(t[k] - t[k_learn])
            diag["u"] = float(u[k])
            diag["y_0"] = float(meas[k, 0])
            diag["y_1"] = float(meas[k, 1])
            rows.append(diag)

        if not np.all(np.isfinite(est)) or np.abs(est).max() > 1e3 or not np.all(np.isfinite(obs.theta)):
            diverged_t = float(t[k])
            diverged_k = k
            diverged_reason = (
                f"nonfinite={not np.all(np.isfinite(est))} "
                f"max|est|={float(np.nanmax(np.abs(est))) if np.any(np.isfinite(est)) else np.inf:.3g}"
            )
            break

    df = pd.DataFrame(rows)
    summary = {
        "model": model_name,
        "run": run_data["name"],
        "mode": mode,
        "t_on": float(t[k_on]),
        "t_learn": float(t[k_learn]),
        "diverged_t": diverged_t,
        "diverged_after_learn": None if diverged_t is None else float(diverged_t - t[k_learn]),
        "diverged_k": diverged_k,
        "reason": diverged_reason,
    }
    return df, summary


def main() -> None:
    out_dir = ROOT / "results" / "cold_start_fix"
    trace_dir = out_dir / "diag_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    _, blob_e, info_e = train("E")
    e_phys = pickle.loads(blob_e)
    e_phys.theta = physical(e_phys.theta)
    blob_ephys = pickle.dumps(e_phys)

    print("Trained E summary:", info_e)
    e_tmp: HybridObserver = pickle.loads(blob_e)
    print(
        f"After training: gamma_inst()={e_tmp.gamma_inst():.4f}, "
        f"gravity_scale_now={e_tmp.gravity_scale_now:.4f}, "
        f"cfg.gamma_inst={e_tmp.config.gamma_inst}, cfg.gravity_scale={e_tmp.config.gravity_scale}, "
        f"cfg.lambda_damp={e_tmp.config.lambda_damp}, cfg.eps_M={e_tmp.config.eps_M}, "
        f"cfg.leakage={e_tmp.config.leakage}, cfg.cl_min_windows={e_tmp.config.cl_min_windows}"
    )

    datasets = {
        "run13_vendor_asis": load_test("run13_vendor_asis"),
        "run14_balance_shadow": load_run14(),
        "run11_largeswing_trial2": load_test("run11_largeswing_trial2"),
    }

    summaries = []
    for run_name, rdata in datasets.items():
        for model_name, blob in (("E", blob_e), ("E-phys", blob_ephys)):
            for mode in ("online", "online +3 s"):
                df, summ = run_trace(model_name, rdata, mode, blob)
                summaries.append(summ)
                fname = f"{run_name}__{model_name}__{mode.replace(' ', '_').replace('+', 'plus')}.csv"
                df.to_csv(trace_dir / fname, index=False)

                print("\n" + "=" * 90)
                print(f"{model_name} | {run_name} | {mode} -> diverged_t={summ['diverged_t']} "
                      f"(dt_learn={summ['diverged_after_learn']}) | {summ['reason']}")
                if len(df):
                    first5 = df[df["t_since_learn"] <= 5.0]
                    print("  First <=5s stats:")
                    print(
                        f"    max n_A={first5['n_A'].max()}, max n_U={first5['n_U'].max()}, "
                        f"max ws_raw_A={first5['ws_raw_A'].max():.4f}, max ws_raw_U={first5['ws_raw_U'].max():.4f}, "
                        f"max ws_active_A={first5['ws_active_A'].max():.4f}, max ws_active_U={first5['ws_active_U'].max():.4f}"
                    )
                    print(
                        f"    max ||Y||_F={first5['Y_F'].max():.2f}, max ||e||={first5['e_norm'].max():.4f}, "
                        f"max ||g_A||={first5['g_A_norm'].max():.2f}, max ||g_U||={first5['g_U_norm'].max():.2f}, "
                        f"max dt*gamma*||W_w g||={first5['step_inst_norm'].max():.4f}"
                    )
                    print(
                        f"    M+m: {first5['M_plus_m'].iloc[0]:.3f} -> min={first5['M_plus_m'].min():.3f}, max={first5['M_plus_m'].max():.3f}, end={df['M_plus_m'].iloc[-1]:.3f}"
                    )
                    print(
                        f"    ml: {first5['ml'].iloc[0]:.4f} -> [{first5['ml'].min():.4f}, {first5['ml'].max():.4f}], end={df['ml'].iloc[-1]:.4f}"
                    )
                    print(
                        f"    I+ml^2: {first5['I_plus_ml2'].iloc[0]:.4f} -> [{first5['I_plus_ml2'].min():.4f}, {first5['I_plus_ml2'].max():.4f}], end={df['I_plus_ml2'].iloc[-1]:.4f}"
                    )
                    print(
                        f"    mgl: {first5['mgl'].iloc[0]:.4f} -> [{first5['mgl'].min():.4f}, {first5['mgl'].max():.4f}], end={df['mgl'].iloc[-1]:.4f}"
                    )
                    print(
                        f"    f0: {first5['f0'].iloc[0]:.4f} -> end={df['f0'].iloc[-1]:.4f} | "
                        f"k_u: {first5['k_u'].iloc[0]:.4f} -> end={df['k_u'].iloc[-1]:.4f} | "
                        f"min_M_eig={df['lam_M_min'].min():.5f}, max_bound={df['bound_ratio'].max():.4f}"
                    )
                    # Snapshot at key times: 0.0, 0.5, 1.0, 2.0, 3.0, and last 5 steps
                    snaps = []
                    for ts in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
                        sub = df[df["t_since_learn"] >= ts]
                        if len(sub):
                            snaps.append(sub.iloc[0])
                    tail = df.tail(5)
                    snap_df = pd.concat([pd.DataFrame(snaps), tail]).drop_duplicates(subset=["k"])
                    cols = [
                        "t_since_learn", "n_A", "n_U", "tr_Om_A", "tr_Om_U", "ws_active_A", "ws_active_U",
                        "Y_F", "e_norm", "step_inst_norm", "M_plus_m", "ml", "I_plus_ml2", "mgl", "lam_M_min", "bound_ratio"
                    ]
                    print(snap_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    pd.DataFrame(summaries).to_csv(out_dir / "diag_summaries.csv", index=False)


if __name__ == "__main__":
    main()
