#!/usr/bin/env python3
"""
Friction on the rig: E's friction residual and the LSTM memories (README §12.5.4, "Friction on the
rig: E's residual and the LSTM memories"). Rig settings of experiments/run_rig_evaluation.py, seed 0.

--part residual
    E against E with its friction residual (HybridObserverConfig(residual=True), the friction LSTM
    with the velocity scale of the run's normalization), on the ten identification runs, the
    staircase and the four held-out runs. Pendulum-velocity error over the second half of each run;
    the residual's cart force, pendulum torque and power; the held-out prediction (0.5 s and
    one-step NMSE) of each model frozen after each run, as in run_rig_evaluation.py.
--part memory   (tests 1-3; A, C, E trained on the three two-tone and three fading runs)
    1. probe: the frozen model's cart acceleration with the pendulum hanging and still, at cart
       velocities from -0.1 to 0.1 m/s, its memory settled at each point (2 s), averaged over
       commands 0, +-0.2, +-0.4 V; the jump across x_dot = 0 at +-0.01 and +-0.005 m/s, and the
       viscous slope, against the cart fit of the recordings (characterise_rig.cart_fit);
    2. error split: the observer's velocity error, second half, cart reversing (|x_dot| < 0.01 m/s)
       and moving (|x_dot| > 0.03 m/s);
    3. held-out one-step and 0.5 s NMSE with the memory as normal and held at its settled value.
--part memory-off   (test 4)
    C's observer with its LSTM memory held at zero, or frozen from 5 s on, against A, C and E, on the
    two-tone runs, the staircase and the held-out pulse train; theta_dot RMSE from 5 s on, split into
    cart starts, stops, smooth motion and standstill.

Velocity errors are scored "as published" and "aligned" (analysis_common.py).

Usage:   python experiments/run_rig_friction_tests.py [--part all|residual|memory|memory-off] [--workers 8]
         (about 20 min for all on 8 cores)
Outputs: results/rig_friction/{residual.csv, memory.csv, memory_off.csv, summary.txt}
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "rig"))
from analysis_common import TIMINGS, rig_observer, rms, run_type, timed  # noqa: E402
from src.benchmark import models as bm  # noqa: E402
from src.benchmark.models import make_twin, settle_memory, teacher_forced, twin_metrics  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from src.rig.rig_data import as_dataset, is_mass_step, load_folder  # noqa: E402

DATA = ROOT / "data" / "rig"
OUT = ROOT / "results" / "rig_friction"
TWIN_METRICS = ("one-step NMSE x_ddot", "one-step NMSE theta_ddot", "0.5 s NMSE x", "0.5 s NMSE theta")
MEM_RUNS = [f"run4_twotone_trial{i}" for i in (1, 2, 3)] + [f"run5_fading_trial{i}" for i in (1, 2, 3)]
MEMOFF_RUNS = [f"run4_twotone_trial{i}" for i in (1, 2, 3)] + ["run3_deadzone_trial1", "run6_heldout_pulse"]
MEMOFF_VARIANTS = ("A", "C", "C, no memory", "C, memory frozen at 5 s", "E")
REV, MOV = 0.01, 0.03
XD = np.array([-0.1, -0.07, -0.04, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.04, 0.07, 0.1])
U_N = np.array([-3.2, -1.6, 0.0, 1.6, 3.2])          # 0, +-0.2, +-0.4 V at 8 N/V
T0_MEM, V_ON = 5.0, 0.01


def _load(run_name: str):
    meta, runs = load_folder(DATA)
    return meta, runs, as_dataset(next(r for r in runs if r.name == run_name))


def _replay(obs, d, on_step=None):
    N = len(d.t)
    est = np.full((N, 4), np.nan)
    obs.reset(np.array([d.meas[0, 0], 0.0, d.meas[0, 1], 0.0]))
    blew = None
    for k in range(N):
        e = obs.update(d.meas[k], d.u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3:
            blew = k
            break
        est[k] = e
        if on_step is not None:
            on_step(obs)
    return est, blew


# ---------------------------------------------------------------------- part 1: E's residual
def residual_job(args: Tuple[str, str]) -> List[Dict[str, Any]]:
    run_name, variant = args
    t0 = time.time()
    meta, runs, d = _load(run_name)
    orig = bm.HybridObserverConfig
    if variant == "E + residual":            # make_observer builds E's config: switch the residual on in it
        setattr(bm, "HybridObserverConfig", functools.partial(orig, residual=True, velocity_scale=bm.normalization(d).vel_scale))
    try:
        obs = rig_observer("E", d, meta)
    finally:
        setattr(bm, "HybridObserverConfig", orig)
    st = {"Fx2": 0.0, "Fth2": 0.0, "P": 0.0, "n": 0}

    def stats(o):
        F = o.residual_force
        st["Fx2"] += float(F[0]) ** 2
        st["Fth2"] += float(F[1]) ** 2
        st["P"] += o.residual_power()
        st["n"] += 1

    est, blew = _replay(obs, d, stats)
    half = d.t >= 0.5 * d.t[-1]
    row: Dict[str, Any] = {"kind": "velocity", "run": run_name, "type": run_type(run_name), "variant": variant,
                           "diverged": float(blew is not None)}
    for timing, e in timed(est).items():
        row[f"{timing}: th_dot RMSE 2nd half"] = rms((e[:, 3] - d.velocities[:, 1])[half])
        row[f"{timing}: x_dot RMSE 2nd half"] = rms((e[:, 1] - d.velocities[:, 0])[half])
    n = max(st["n"], 1)
    row.update({"residual force RMS cart [N]": (st["Fx2"] / n) ** 0.5, "residual torque RMS pend [N m]": (st["Fth2"] / n) ** 0.5,
                "residual power mean [W]": st["P"] / n, "seconds": time.time() - t0})
    rows = [row]
    if blew is None and not is_mass_step(run_name):
        twin = make_twin(obs)
        for test in (r for r in runs if r.role == "test"):
            r: Dict[str, Any] = {"kind": "prediction", "run": run_name, "type": run_type(run_name), "variant": variant, "test": test.name}
            try:
                r.update(twin_metrics(twin, as_dataset(test)))
            except (FloatingPointError, np.linalg.LinAlgError):
                r.update({k: np.nan for k in TWIN_METRICS})
            rows.append(r)
    return rows


def residual_summary(df: pd.DataFrame) -> str:
    v = df[df.kind == "velocity"]
    p = df[df.kind == "prediction"]
    types = ["Free swing", "Two-tone", "Fading", "Mass step"]
    out = ["E's friction residual on the rig (pendulum-velocity error, second half, median per run type [rad/s])"]
    for timing in TIMINGS:
        t = v.pivot_table(index="variant", columns="type", values=f"{timing}: th_dot RMSE 2nd half", aggfunc="median")
        out += [f"  {timing}", t.reindex(columns=types + ["Staircase", "Held-out"]).to_string(float_format=lambda x: f"{x:.4f}")]
    for timing in TIMINGS:
        t = v[v.type.isin(["Staircase", "Held-out"])].pivot_table(index="run", columns="variant", values=f"{timing}: th_dot RMSE 2nd half")
        out += [f"  staircase and held-out runs, per run, {timing}", t.to_string(float_format=lambda x: f"{x:.4f}")]
    r = v[v.variant == "E + residual"]
    out += ["  residual: cart force RMS [N], pendulum torque RMS [N m] per run",
            r[["run", "residual force RMS cart [N]", "residual torque RMS pend [N m]", "residual power mean [W]"]].to_string(index=False, float_format=lambda x: f"{x:.4g}")]
    per_run = p.groupby(["variant", "type", "run"])["0.5 s NMSE theta"].median().reset_index()
    t = per_run.pivot_table(index="variant", columns="type", values="0.5 s NMSE theta", aggfunc="median")
    out += ["  held-out 0.5 s theta NMSE by training run type (median over the trials of each training run's median over the held-out runs)",
            t.to_string(float_format=lambda x: f"{x:.3g}")]
    for timing in TIMINGS:
        f = v[v.type == "Free swing"].pivot_table(index="run", columns="variant", values=f"{timing}: th_dot RMSE 2nd half")
        ch = 100 * (f["E + residual"] / f["E"] - 1)
        out.append(f"  free swings, change with the residual, {timing}: {ch.min():.0f} to {ch.max():.0f} %")
    t = p.pivot_table(index="run", columns="variant", values="0.5 s NMSE theta", aggfunc="median")
    t["ratio"] = t["E + residual"] / t["E"]
    out += ["  per training run (median over the held-out runs)", t.to_string(float_format=lambda x: f"{x:.3g}")]
    return "\n".join(out)


# ---------------------------------------------------------------------- part 2: memory tests 1-3
class HeldMemory:
    """The frozen twin with its memory held at mem0 (no history)."""

    def __init__(self, twin):
        self.twin, self.n_mem, self.mem0 = twin, twin.n_mem, np.zeros(twin.n_mem)

    def evaluate(self, q, q_dot, u, mem):
        a, _ = self.twin.evaluate(q, q_dot, u, self.mem0)
        return a, np.zeros(self.n_mem)


def seg_rmse(err, xd_ref, mask):
    out = {}
    for name, m in (("reversing", mask & (np.abs(xd_ref) < REV)), ("moving", mask & (np.abs(xd_ref) > MOV))):
        out[name] = rms(err[m]) if m.any() else np.nan
        out[name + " frac"] = float(m.sum() / max(mask.sum(), 1))
    return out


def memory_job(args: Tuple[str, str]) -> List[Dict[str, Any]]:
    run_name, model = args
    t0 = time.time()
    meta, runs, data = _load(run_name)
    obs = rig_observer(model, data, meta)
    est, _ = _replay(obs, data)
    rows: List[Dict[str, Any]] = []
    base = {"run": run_name, "model": model}
    half = data.t >= 0.5 * data.t[-1]
    xd_ref = data.velocities[:, 0]
    for timing, e in timed(est).items():
        err = e[:, [1, 3]] - data.velocities
        for j, ch in enumerate(("x_dot", "th_dot")):
            rows.append({**base, "kind": "split", "timing": timing, "channel": ch, **seg_rmse(err[:, j], xd_ref, half)})
    twin = make_twin(obs)
    x0 = float(np.median(data.positions[:, 0]))
    for u in U_N:
        for xd in XD:
            q, qd, uu = np.array([x0, np.pi]), np.array([xd, 0.0]), np.array([u])
            mem = settle_memory(twin, q, qd, uu)
            rows.append({**base, "kind": "probe", "u [N]": u, "x_dot": xd, "x_ddot": float(twin.evaluate(q, qd, uu, mem)[0][0])})
    variants = [("normal", twin)] + ([("memory held", HeldMemory(twin))] if twin.n_mem else [])
    for test in (as_dataset(r) for r in runs if r.role == "test"):
        for vname, tw in variants:
            if isinstance(tw, HeldMemory):
                tw.mem0 = settle_memory(twin, test.positions[0], test.velocities[0], test.u[:1])
            try:
                r = {**base, "kind": "heldout", "test": test.name, "variant": vname, **twin_metrics(tw, test)}
                acc, _ = teacher_forced(tw, test)
                sp = seg_rmse(acc[:, 0] - test.accel[:, 0], test.velocities[:, 0], np.ones(len(test.t), dtype=bool))
                r.update({f"x_ddot err {k}": v for k, v in sp.items()})
            except (FloatingPointError, np.linalg.LinAlgError):
                r = {**base, "kind": "heldout", "test": test.name, "variant": vname}
            rows.append(r)
    rows[0]["seconds"] = time.time() - t0
    return rows


def memory_summary(df: pd.DataFrame) -> str:
    import characterise_rig as cr
    th, r2 = cr.cart_fit(DATA, MEM_RUNS)
    ref = dict(zip(cr.CART_TERMS, th))
    jump_rec = -(ref["Coulomb +x [m/s2]"] + ref["Coulomb -x [m/s2]"]) - 0.02 * ref["viscous [1/s]"]
    fmt = lambda x: f"{x:.4g}"  # noqa: E731
    out = ["LSTM memories and the rig's friction (tests 1-3)",
           f"  cart fit of the recordings (R2 {r2:.3f}): Coulomb +x {ref['Coulomb +x [m/s2]']:.3f}, -x {ref['Coulomb -x [m/s2]']:.3f} m/s2, "
           f"viscous {ref['viscous [1/s]']:.3f} 1/s; drop across x_dot = 0 (+-0.01 m/s): {-jump_rec:.3f} m/s2"]
    p = df[df.kind == "probe"]
    g = p.groupby(["model", "run", "x_dot"])["x_ddot"].mean().unstack()
    probe = pd.DataFrame({"drop +-0.01 [m/s2]": -(g[0.01] - g[-0.01]), "drop +-0.005": -(g[0.005] - g[-0.005]),
                          "slope [1/s]": -0.5 * ((g[0.1] - g[0.04]) + (g[-0.04] - g[-0.1])) / 0.06})
    out += ["  1. probe (drop in cart acceleration across x_dot = 0, mean over commands)", probe.to_string(float_format=fmt),
            "     range per model:", probe.groupby("model").agg(["min", "max"]).to_string(float_format=fmt)]
    s = df[df.kind == "split"]
    for timing in TIMINGS:
        t = s[(s.timing == timing) & s.run.str.contains("twotone")].groupby(["channel", "model"])[["reversing", "moving", "reversing frac"]].median()
        out += [f"  2. error split, two-tone runs, median over trials, {timing}", t.to_string(float_format=fmt)]
    h = df[df.kind == "heldout"]
    t = h.groupby(["model", "variant"])[["one-step NMSE x_ddot", "one-step NMSE theta_ddot", "0.5 s NMSE theta"]].median()
    out += ["  3. held-out NMSE, median over 4 held-out runs x 6 training runs", t.to_string(float_format=fmt)]
    return "\n".join(out)


# ---------------------------------------------------------------------- part 3: memory off (test 4)
def hold_memory(obs, t_hold: float):
    base = obs.__class__

    class Held(base):  # type: ignore[misc, valid-type]
        _held: Any = None                    # (c_hat, h_hat) held from t_hold on; set by the caller

        def _euler_step(self, y, u, dt):
            super()._euler_step(y, u, dt)
            if self.t >= t_hold:
                if self._held is None:
                    self._held = (self.c_hat.copy(), self.h_hat.copy())
                self.c_hat, self.h_hat = self._held[0].copy(), self._held[1].copy()

    obs.__class__ = Held
    return obs


def phases(xd: np.ndarray) -> Dict[str, np.ndarray]:
    fast = np.abs(xd) > V_ON
    up = np.flatnonzero(~fast[:-1] & fast[1:])
    down = np.flatnonzero(fast[:-1] & ~fast[1:])
    start = np.zeros_like(fast)
    stop = np.zeros_like(fast)
    for i in up:
        start[max(0, i - 50):i + 150] = True
    for i in down:
        stop[max(0, i - 150):i + 50] = True
    edge = start | stop
    return {"starting": start, "stopping": stop, "smooth": ~edge & (np.abs(xd) > 3 * V_ON), "still": ~edge & ~fast}


def memoff_job(args: Tuple[str, str]) -> List[Dict[str, Any]]:
    run_name, variant = args
    t0 = time.time()
    meta, runs, data = _load(run_name)
    obs = rig_observer(variant[0], data, meta)
    if variant.startswith("C, "):
        hold_memory(obs, 0.0 if variant == "C, no memory" else T0_MEM)
    N = len(data.t)
    est = np.full((N, 4), np.nan)
    obs.reset(np.array([data.meas[0, 0], 0.0, data.meas[0, 1], 0.0]))
    if variant.startswith("C, "):
        obs._held = None if variant.endswith("5 s") else (np.zeros_like(obs.c_hat), np.zeros_like(obs.h_hat))
    for k in range(N):
        e = obs.update(data.meas[k], data.u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3:
            break
        est[k] = e
    late = data.t >= T0_MEM
    rows = []
    for timing, e in timed(est).items():
        err = e[:, [1, 3]] - data.velocities
        for ph, m in list(phases(data.velocities[:, 0]).items()) + [("all", np.ones(N, dtype=bool))]:
            m = m & late
            rows.append({"run": run_name, "variant": variant, "timing": timing, "phase": ph, "fraction": float(m.sum() / late.sum()),
                         "x_dot": rms(err[m, 0]), "th_dot": rms(err[m, 1])})
    rows[0]["seconds"] = time.time() - t0
    return rows


def memoff_summary(df: pd.DataFrame) -> str:
    out = ["C's observer with its memory off (test 4): theta_dot RMSE from 5 s on [rad/s]"]
    for timing in TIMINGS:
        d = df[df.timing == timing]
        t = d[d.phase == "all"].pivot_table(index="variant", columns="run", values="th_dot").reindex(list(MEMOFF_VARIANTS))
        st = d[(d.phase == "starting") & d.run.isin(["run4_twotone_trial2", "run4_twotone_trial3"])].pivot_table(index="variant", columns="run", values="th_dot")
        out += [f"  {timing}: whole run from 5 s", t.to_string(float_format=lambda x: f"{x:.4f}"),
                f"  {timing}: at cart starts, two-tone trials 2 / 3", st.reindex(list(MEMOFF_VARIANTS)).to_string(float_format=lambda x: f"{x:.4f}")]
        ph = d[d.run.isin(["run4_twotone_trial2", "run4_twotone_trial3"])].pivot_table(index=["variant"], columns="phase", values="th_dot", aggfunc=["min", "max"])
        out += [f"  {timing}: by phase, two-tone trials 2-3 (min, max)", ph.to_string(float_format=lambda x: f"{x:.4f}")]
    fr = df[(df.variant == "E") & (df.timing == "as published")].pivot_table(index="run", columns="phase", values="fraction")
    out += ["  share of samples per phase", fr.round(3).to_string()]
    return "\n".join(out)


# ---------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("all", "residual", "memory", "memory-off"), default="all")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    parts = ("residual", "memory", "memory-off") if a.part == "all" else (a.part,)
    _, runs = load_folder(DATA)
    res_runs = [r.name for r in runs if r.role != "test" and not r.name.startswith("run1")] + [r.name for r in runs if r.role == "test"]
    plans = {"residual": (residual_job, [(n, v) for n in res_runs for v in ("E", "E + residual")], "residual.csv", residual_summary),
             "memory": (memory_job, [(r, m) for r in MEM_RUNS for m in ("A", "C", "E")], "memory.csv", memory_summary),
             "memory-off": (memoff_job, [(r, v) for r in MEMOFF_RUNS for v in MEMOFF_VARIANTS], "memory_off.csv", memoff_summary)}
    texts = []
    for part in parts:
        fn, jobs, csv, summ = plans[part]
        if not a.summary_only:
            t0 = time.time()
            with ProcessPoolExecutor(a.workers) as ex:
                rows = [r for rs in ex.map(fn, jobs) for r in rs]
            print(f"{part}: {len(jobs)} replays in {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / csv, index=False)
        texts.append(summ(pd.read_csv(OUT / csv)))
    pd.set_option("display.width", 250)
    text = "\n\n".join(texts)
    (OUT / ("summary.txt" if a.part == "all" else f"summary_{a.part}.txt")).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
