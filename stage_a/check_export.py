"""
Stage A, step 3 (Python side): check the exported parameter file and write the MATLAB check data.

1. Read stage_a/frozen_e_params_swingup.m back and compare it with the parameters of a fresh training
   run on the same recording (train_export.train, rigid-pendulum form).
2. Replay run17 (all four trials) and run16 through
     a. FrozenObserver with the file's values vs FrozenObserver with the exact trained values, and
     b. FrozenObserver with the file's values vs the trained HybridObserver itself (learning off, its
        parameters set to the rigid-pendulum form): the model the export stands for.
   Both should agree to round-off.
3. Write stage_a/check_swingup_params.mat: a 5 s stretch of the training recording (the final swing
   and the catch) with the command as the observer block sees it (clipped to +-2.5 V), plus the
   expected estimates of a fresh FrozenObserver (with the one-step command delay, as obs_step.m) in the
   rig's logged units.

  python stage_a/check_export.py [run17_swingup_trial3]
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT, ROOT / "experiments", ROOT / "scripts" / "rig"):
    sys.path.insert(0, str(p))

from frozen_observer import N_PER_V, FrozenObserver, physical  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from train_export import read_m, train  # noqa: E402

U_CLIP = 2.5
RECORDINGS = {
    "run17_swingup_fail1": ROOT / "data/rig_2026-12-03/run17_swingup_fail1.csv",
    "run17_swingup_trial1": ROOT / "data/rig_2026-12-03/run17_swingup_trial1.csv",
    "run17_swingup_trial2": ROOT / "data/rig_2026-12-03/run17_swingup_trial2.csv",
    "run17_swingup_trial3": ROOT / "data/rig_2026-12-03/run17_swingup_trial3.csv",
    "run16_balance_obs": ROOT / "data/rig_2026-12-02/run16_balance_obs.csv",
}
STRETCH = (22.0, 27.0)          # s: the final swing and the catch of run17 trial 3 (catch at 24.706 s)
TOL = 1e-9


def load(path: Path):
    """time, cart position, logged angle and the clipped command [V], exactly as the block sees them."""
    r = np.genfromtxt(path, delimiter=",", skip_header=1)[:, :4]
    return r[:, 0], r[:, 1], r[:, 2], np.clip(r[:, 3], -U_CLIP, U_CLIP)


def replay(obs: FrozenObserver, x, ang, u_v) -> np.ndarray:
    return np.array([obs.step(np.array([x[k], 2 * np.pi - ang[k]]), N_PER_V * u_v[k]) for k in range(len(x))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", nargs="?", default="run17_swingup_trial3")
    ap.add_argument("--params", default=str(HERE / "frozen_e_params_swingup.m"))
    ap.add_argument("--mat", default=str(HERE / "check_swingup_params.mat"))
    a = ap.parse_args()

    p_file = read_m(Path(a.params))
    obs, info = train(a.recording)
    p_ref = physical(info["p_learned"])
    rel = np.abs(p_file - p_ref) / np.maximum(np.abs(p_ref), 1e-12)
    print(f"{a.params}: max relative difference from a fresh training run on {a.recording}: "
          f"{rel.max():.2g} (12 printed digits)")

    hyb = copy.deepcopy(obs)
    hyb.theta = p_ref.copy()
    worst_all = 0.0
    for name, path in RECORDINGS.items():
        t, x, ang, u_v = load(path)
        est_file = replay(FrozenObserver(p_file, delay=True), x, ang, u_v)
        est_ref = replay(FrozenObserver(p_ref, delay=True), x, ang, u_v)
        d_a = float(np.abs(est_file - est_ref).max())
        # b. against the trained HybridObserver (no delay: it uses the current command, as the
        #    FrozenObserver with delay=False; the delay itself is the same code path either way)
        fo = FrozenObserver(p_file, delay=False)
        o = copy.deepcopy(hyb)
        o.reset(np.array([x[0], 0.0, 2 * np.pi - ang[0], 0.0]), reset_weights=False)
        d_b = 0.0
        for k in range(len(x)):
            y, u = np.array([x[k], 2 * np.pi - ang[k]]), N_PER_V * u_v[k]
            fo.step(y, u)
            e = o.update(y, np.array([u]), DT)
            d_b = max(d_b, float(np.abs(e - np.r_[fo.q[0], fo.qd[0], fo.q[1], fo.qd[1]]).max()))
        ok = np.all(np.isfinite(est_file)) and d_a < 1e-6 and d_b < 1e-6
        worst_all = max(worst_all, d_a, d_b)
        print(f"  {name:22s} {len(x):6d} samples: file vs exact values {d_a:.2g}, "
              f"file vs trained HybridObserver {d_b:.2g}  -> {'PASS' if ok else 'FAIL'}")
    print(f"largest difference over all recordings: {worst_all:.2g}")

    # ---- the MATLAB check data
    t, x, ang, u_v = load(RECORDINGS[a.recording])
    k = (t >= STRETCH[0] - 1e-9) & (t < STRETCH[1] - 1e-9)
    t, x, ang, u_v = t[k], x[k], ang[k], u_v[k]
    est = replay(FrozenObserver(p_file, delay=True), x, ang, u_v)
    est_logged = np.column_stack([est[:, 0], est[:, 1], 2 * np.pi - est[:, 2], -est[:, 3]])
    col = lambda v: np.asarray(v, dtype=np.float64).reshape(-1, 1)  # noqa: E731
    savemat(a.mat, {"time_s": col(t), "cart_pos": col(x), "pend_angle": col(ang), "command_v": col(u_v),
                    "est_expected": est_logged, "p_expected": col(p_file),
                    "tol": np.array([[TOL]])}, format="5", do_compression=False, oned_as="column")
    print(f"wrote {a.mat}: {a.recording} {t[0]:.3f}-{t[-1]:.3f} s ({len(t)} samples), "
          f"command clipped to +-{U_CLIP} V, expected estimates in logged units")


if __name__ == "__main__":
    main()
