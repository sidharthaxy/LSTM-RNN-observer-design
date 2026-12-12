#!/usr/bin/env python3
"""
Approach E's `gain_norm` option (normalization of the instantaneous law), evaluated against the
original E. OFFLINE REPLAYS of rig recordings and simulations; nothing here ran on the rig.

Variants (HybridObserverConfig attributes, set online / also in training):
    original          gain_norm = "none" (E as on main)
    a                 "scale" online only     (training as on main)
    b                 "inertia" online only
    a+b               "both" online only
    a+b in training   "both" in training and online
    cold_start        cold_start = True in training and online (only with --root at a tree of
                      branch fix/approach-e-cold-start, which has that option; a reference)

Subcommands:
  replays   The online-vs-frozen study of experiments/run_online_vs_frozen.py for E and E-phys on its six
            1 Dec runs: trained on data/rig/run4_twotone_trial2, then frozen / online with the memory
            emptied at the learning start (and 3 s later) / online with the training memory kept; and E
            started from its physics prior (no training) with an empty memory, at the same two learning
            starts. Writes results/e_gain_norm/replays.csv (or --out).
  run-with  Runs another experiment script with gain_norm forced on in every E it builds (all processes,
            through a generated sitecustomize hook): run-with --gain-norm both -- experiments/x.py args.
            For the experiments where E learns from its prior (shared benchmark, 6 Nov rig replays,
            untrained replay, swing-up training) online-only and in-training are the same thing.
  table     One table, every metric, a column per variant, with a regression flag against the original:
            table --col original=DIR --col a=DIR ... --replays CSV [CSV ...] --out CSV  (DIR: a results/ folder;
            "a+b in training" takes the a+b folder: outside the replays its E learns from the prior anyway)

Usage:
  E_EVAL_ROOT=<tree> python experiments/run_e_gain_norm.py replays --variants original a b a+b "a+b in training"
  python experiments/run_e_gain_norm.py run-with --gain-norm both -- experiments/run_untrained_balance.py --workers 8
  python experiments/run_e_gain_norm.py table --col original=... --col "a+b"=... --replays ... --out table.csv
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("E_EVAL_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

VARIANTS: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {   # name: (online settings, training settings)
    "original": ({}, {}),
    "a": ({"gain_norm": "scale"}, {}),
    "b": ({"gain_norm": "inertia"}, {}),
    "a+b": ({"gain_norm": "both"}, {}),
    "a+b in training": ({"gain_norm": "both"}, {"gain_norm": "both"}),
    "cold_start": ({"cold_start": True}, {"cold_start": True}),
}
LEARN_MODES = ("online", "online +3 s", "online, memory kept")
MAIN_WINDOW = {"run13_vendor_asis": "balancing 6-29.8 s"}          # the swing runs: "from release + 1 s"


# ---------------------------------------------------------------------- replays
def _configure(obs: Any, settings: Dict[str, Any]) -> Any:
    for k, v in settings.items():
        if not hasattr(obs.config, k):
            raise SystemExit(f"this tree's E has no option {k!r} (E_EVAL_ROOT={ROOT})")
        setattr(obs.config, k, v)
    return obs


def _rig_E() -> Any:
    """E with the settings of run_online_vs_frozen.train, before any data."""
    import run_online_vs_frozen as ovf
    from src.benchmark.models import make_observer
    from src.rig.rig_data import as_dataset, calibration_from_metadata, load_folder
    meta, runs = load_folder(ovf.TRAIN_DIR)
    d = as_dataset(next(r for r in runs if r.name == ovf.TRAIN_RUN))
    wn = float(meta["pendulum_natural_frequency_rad_s"])
    cal = calibration_from_metadata(meta)
    if cal is not None:
        wn = cal["natural_frequency"]
    obs = make_observer("E", d, 0, gravity_scale=wn ** 2 if wn > 0 else None,
                        constant_force=True, command_sign_force=True, inertia_leakage=1.0,
                        inertia_margin=0.02, change_detection=False,
                        coupling_from_pendulum=True, learn_gravity_scale=True, calibration=cal)
    return obs, d


def train_job(variant: str) -> Tuple[str, bytes, bytes]:
    """(variant, trained E, its rigid-pendulum form E-phys): run_online_vs_frozen.train with the training settings."""
    import run_online_vs_frozen as ovf
    obs, d = _rig_E()
    _configure(obs, VARIANTS[variant][1])
    obs.reset(np.array([d.meas[0, 0], 0.0, d.meas[0, 1], 0.0]))
    for k in range(len(d.t)):
        obs.update(d.meas[k], d.u[k], ovf.DT)
    _configure(obs, VARIANTS[variant][0])
    phys = pickle.loads(pickle.dumps(obs))
    phys.theta = ovf.physical(phys.theta)
    return variant, pickle.dumps(obs), pickle.dumps(phys)


def replay_job(args: Tuple[str, str, str, str, str, bytes]) -> Dict[str, Any]:
    import run_online_vs_frozen as ovf
    variant, model, start, run, mode, blob = args
    row = ovf.replay((model, run, mode, blob))["row"]
    win = MAIN_WINDOW.get(run, "from release + 1 s")
    out = {"variant": variant, "model": model, "start": start, "run": run, "mode": mode,
           "learning from [s]": row.get("learning from [s]"), "diverged at [s]": row.get("diverged at [s]"),
           "th_dot RMSE [mrad/s]": row.get(f"th_dot RMSE [mrad/s], {win}", np.nan),
           "x_dot RMSE [mm/s]": row.get(f"x_dot RMSE [mm/s], {win}", np.nan), "window": win}
    if out["diverged at [s]"] is not None and np.isfinite(out["diverged at [s]"]):
        out["th_dot RMSE [mrad/s]"] = out["x_dot RMSE [mm/s]"] = np.inf
    return out


def replays(variants: List[str], workers: int, out: Path) -> None:
    import run_online_vs_frozen as ovf
    # online-only variants share the original training; their frozen rows would equal the original's
    online_only = [v for v in variants if not VARIANTS[v][1]]
    to_train = (["original"] if online_only else []) + [v for v in variants if VARIANTS[v][1]]
    with ProcessPoolExecutor(workers) as ex:
        trained = {v: (e, p) for v, e, p in ex.map(train_job, to_train)}
    for v in online_only:
        e, p = (pickle.loads(b) for b in trained["original"])
        trained[v] = (pickle.dumps(_configure(e, VARIANTS[v][0])), pickle.dumps(_configure(p, VARIANTS[v][0])))
    jobs = []
    runs = [ovf.VENDOR] + list(ovf.SWING)
    for v in variants:
        e_blob, p_blob = trained[v]
        for run in runs:
            for model, blob in (("E", e_blob), ("E-phys", p_blob)):
                modes = LEARN_MODES + (("frozen",) if (VARIANTS[v][1] or v == "original") else ())
                jobs += [(v, model, "trained", run, mode, blob) for mode in modes]
            prior, _ = _rig_E()
            _configure(prior, VARIANTS[v][0])
            jobs += [(v, "E", "prior", run, mode, pickle.dumps(prior)) for mode in ("online", "online +3 s")]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(replay_job, jobs))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    df["diverged"] = df["diverged at [s]"].notna()
    print(df.groupby(["variant", "start", "mode"]).agg(divergences=("diverged", "sum"), n=("diverged", "size"),
                                                         median_th=("th_dot RMSE [mrad/s]", "median")).to_string())


# ---------------------------------------------------------------------- run-with
HOOK = '''"""Generated by experiments/run_e_gain_norm.py: forces gain_norm={mode!r} on every HybridObserver."""
import dataclasses
try:
    from src.observers import hybrid_observer as _h
except Exception:   # not run from a tree with src/ on the path
    _h = None
if _h is not None and not getattr(_h.HybridObserver, "_gain_norm_forced", False):
    _init = _h.HybridObserver.__init__
    def __init__(self, config=None, *a, **k):
        cfg = config or _h.HybridObserverConfig()
        _init(self, dataclasses.replace(cfg, gain_norm={mode!r}), *a, **k)
    _h.HybridObserver.__init__ = __init__
    _h.HybridObserver._gain_norm_forced = True
'''


def run_with(mode: str, cmd: List[str], cwd: Path) -> int:
    hook = cwd / "results" / "e_gain_norm" / f"hook_{mode}"
    hook.mkdir(parents=True, exist_ok=True)
    (hook / "sitecustomize.py").write_text(HOOK.format(mode=mode))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(hook), str(cwd)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return subprocess.call([sys.executable] + cmd, cwd=cwd, env=env)


# ---------------------------------------------------------------------- table
def _metrics(R: Path) -> Dict[Tuple[str, str], Tuple[float, str]]:
    """{(experiment, metric): (value, better)} from one results/ folder (E rows only)."""
    out: Dict[Tuple[str, str], Tuple[float, str]] = {}

    def add(exp: str, metric: str, v: Any, better: str = "lower") -> None:
        out[(exp, metric)] = (float(v) if v is not None and not (isinstance(v, str)) else np.nan, better)

    p = R / "shared_benchmark" / "velocity_runs.csv"
    if p.exists():
        a = pd.read_csv(p)
        a = a[a.model == "E"] if "model" in a else a
        for warm, lab in ((False, "cold"), (True, "warm")):
            g = a[a["warm start"] == warm].groupby("scenario").median(numeric_only=True)
            for s in g.index:
                for m, grp in (("RMSE th_dot steady", "steady"), ("RMSE x_dot steady", "steady"),
                               ("RMSE th_dot transient", "start-up"), ("RMSE x_dot transient", "start-up"),
                               ("peak th_dot err 0.1-2 s", "start-up"), ("peak x_dot err 0.1-2 s", "start-up"),
                               ("RMSE th_dot post-shift", "post-step"), ("RMSE x_dot post-shift", "post-step")):
                    if m in g and pd.notna(g.loc[s, m]):
                        add(f"sim {grp}", f"{s} {lab}: {m}", g.loc[s, m])
            add("sim", f"divergences ({lab} start)", a[a["warm start"] == warm].diverged.sum())
        t = pd.read_csv(R / "shared_benchmark" / "held_out_twins.csv")
        t = t[t.model == "E"] if "model" in t else t
        for s, g in t.groupby("scenario"):
            for m in ("one-step NMSE x_ddot", "one-step NMSE theta_ddot", "0.5 s NMSE x", "0.5 s NMSE theta"):
                add("sim held-out", f"{s}: {m}", g[m].median())
    p = R / "rig_E" / "velocity.csv"
    if p.exists():
        a = pd.read_csv(p)
        a = (a[a.model == "E"] if "model" in a else a).set_index("run")
        for r in a.index:
            for c, grp in (("th_dot RMSE vs ref, second half", "steady"), ("x_dot RMSE vs ref, second half", "steady"),
                           ("th_dot RMSE vs ref, 0.1-5 s", "0.1-5 s"), ("x_dot RMSE vs ref, 0.1-5 s", "0.1-5 s")):
                add(f"6 Nov rig {grp}", f"{r}: {c}", a.loc[r, c])
            add("6 Nov rig", f"{r}: diverged", float(bool(a.loc[r, "diverged"])))
    p = R / "untrained_balance" / "replay.csv"
    if p.exists():
        a = pd.read_csv(p)
        for m in ("E", "E-phys"):
            for k in sorted(a[a.model == m].kind.unique()):
                A = a[(a.model == m) & (a.kind == k)]
                add("untrained replay", f"{m} {k}: divergences", A["diverged at [s]"].notna().sum())
                for c in ("th_dot RMSE [mrad/s]", "x_dot RMSE [mm/s]", "start-up peak |th_dot err| after switch-on [rad/s]"):
                    add("untrained replay", f"{m} {k}: median {c}", A[c].median())
        for f in ("closed_loop", "sensitivity"):
            a = pd.read_csv(R / "untrained_balance" / f"{f}.csv")
            for (m, k), A in a[a.model.isin(["E", "E-phys"])].groupby(["model", "kind"]):
                add(f"untrained {f.replace('_', ' ')}", f"{m} {k}: balanced 60 s (of {len(A)})", A["balanced 60 s"].sum(), "higher")
    p = R / "swingup_training" / "training.csv"
    if p.exists():
        a = pd.read_csv(p)
        A = a[a.model == "E"].set_index("trained on")
        for r in A.index:
            for c in [c for c in A.columns if "RMSE" in c]:
                if pd.notna(A.loc[r, c]):
                    add("swing-up while learning", f"E on {r}: {c}", A.loc[r, c])
            add("swing-up while learning", f"E on {r}: bounded", int(bool(A.loc[r, "bounded"])), "higher")
        h = pd.read_csv(R / "swingup_training" / "heldout.csv")
        for r, g in h[h.model == "E"].groupby("trained on"):
            for c in ("one-step NMSE x_ddot", "one-step NMSE theta_ddot", "0.5 s NMSE x", "0.5 s NMSE theta"):
                add("swing-up held-out", f"E on {r}: {c}", g[c].median())
        cl = pd.read_csv(R / "swingup_training" / "closed_loop.csv")
        gcol = next((c for c in cl.columns if "N/V" in c or c.lower().startswith("motor") or c.lower() == "gain"), None)
        for m in ("E", "E-phys"):
            A = cl[cl.model == m]
            if gcol is not None:
                for gv, G in A.groupby(gcol):
                    add("swing-up closed loop", f"{m} at {gv}: balanced 60 s (of {len(G)})", G["balanced 60 s"].sum(), "higher")
            else:
                add("swing-up closed loop", f"{m}: balanced 60 s (of {len(A)})", A["balanced 60 s"].sum(), "higher")
        t = pd.read_csv(R / "swingup_training" / "taps_closed_loop.csv")
        for m in ("E", "E-phys"):
            A = t[t.model == m]
            add("swing-up after taps", f"{m}: balanced 60 s (of {len(A)})", A["balanced 60 s"].sum(), "higher")
    return out


def _replay_metrics(df: pd.DataFrame) -> Dict[str, Dict[Tuple[str, str], Tuple[float, str]]]:
    cols: Dict[str, Dict[Tuple[str, str], Tuple[float, str]]] = {}
    for v, D in df.groupby("variant"):
        o = cols.setdefault(v, {})
        for (start, mode), G in D.groupby(["start", "mode"]):
            exp = {"trained": "online vs frozen", "prior": "online vs frozen, from the prior"}[start]
            o[(exp, f"{mode}: divergences (of {len(G)})")] = (float(G["diverged at [s]"].notna().sum()), "lower")
            for _, r in G.sort_values(["model", "run"]).iterrows():
                o[(exp, f"{r.model} {r.run} {mode}: th_dot RMSE [mrad/s] (inf = diverged)")] = (float(r["th_dot RMSE [mrad/s]"]), "lower")
    return cols


def table(cols: List[str], replay_csvs: List[Path], out: Path) -> None:
    named = [c.split("=", 1) for c in cols]
    data = {name: _metrics(Path(d)) for name, d in named}
    if replay_csvs:
        rep = _replay_metrics(pd.concat([pd.read_csv(p) for p in replay_csvs]))
        for name in list(data) + [v for v in rep if v not in data]:
            data.setdefault(name, {}).update(rep.get(name, {}))
    names = list(data)
    keys: List[Tuple[str, str]] = []
    for n in names:
        keys += [k for k in data[n] if k not in keys]
    rows = []
    for k in keys:
        better = next(data[n][k][1] for n in names if k in data[n])
        row: Dict[str, Any] = {"experiment": k[0], "metric": k[1], "better": better}
        base = data[names[0]].get(k, (np.nan, better))[0]
        for n in names:
            v = data[n].get(k, (np.nan, better))[0]
            row[n] = v
            if n == names[0] or not np.isfinite(base) and not np.isinf(base):
                continue
            worse = (v < base) if better == "higher" else (v > base)
            rel = np.inf if np.isinf(v) and not np.isinf(base) else (0.0 if v == base else abs(v - base) / max(abs(base), 1e-12))
            if np.isnan(v):
                row[f"{n} flag"] = ""
            elif worse and (rel > 0.02 or "divergences" in k[1] or "balanced 60 s" in k[1] or k[1].endswith((": bounded", ": diverged"))):
                row[f"{n} flag"] = "⚠"
            else:
                row[f"{n} flag"] = ""
        rows.append(row)
    d = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f"{len(d)} metrics -> {out}")
    for n in names[1:]:
        if f"{n} flag" in d:
            print(f"  {n}: {int((d[f'{n} flag'] == '⚠').sum())} regressions against {names[0]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replays")
    r.add_argument("--variants", nargs="+", default=["original", "a", "b", "a+b", "a+b in training"], choices=list(VARIANTS))
    r.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    r.add_argument("--out", type=Path, default=ROOT / "results" / "e_gain_norm" / "replays.csv")
    w = sub.add_parser("run-with")
    w.add_argument("--gain-norm", required=True, choices=["none", "scale", "inertia", "both"])
    w.add_argument("command", nargs=argparse.REMAINDER)
    t = sub.add_parser("table")
    t.add_argument("--col", action="append", default=[], help="NAME=results folder; the first is the baseline")
    t.add_argument("--replays", nargs="*", type=Path, default=[])
    t.add_argument("--out", type=Path, default=ROOT / "results" / "e_gain_norm" / "table.csv")
    a = ap.parse_args()
    if a.cmd == "replays":
        replays(a.variants, a.workers, a.out)
    elif a.cmd == "run-with":
        cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
        raise SystemExit(run_with(a.gain_norm, cmd, ROOT))
    else:
        table(a.col, a.replays, a.out)


if __name__ == "__main__":
    main()
