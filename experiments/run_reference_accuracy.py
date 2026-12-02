#!/usr/bin/env python3
"""
Accuracy of the rig's velocity reference (README §12.4).

The reference is the zero-phase Savitzky-Golay derivative of the recorded angle (cubic, 0.301 s;
reference_derivatives in src/rig/rig_data.py). Its error cannot be measured against a velocity
sensor, so it is measured against a known truth built from each recording:

  1. truth: the recording's angle band-limited to 20 rad/s (mirror-extended FFT, so no edge jump),
     with its exact derivative from the same spectrum (i w X);
  2. the truth re-quantized to encoder steps (2 pi / 2048 rad, about the hanging position);
  3. the reference applied to the quantized truth, and to the unquantized truth;
  4. errors: total (quantized reference - true derivative), smoothing (unquantized reference - true),
     quantization (quantized - unquantized reference), the gain of the unquantized reference, scored
     over the second half of each run (and, as a check, over the whole run without 1 s at each end).

Also the clean-sine check: a sine at the pendulum's 5.478 rad/s, with and without quantization.

Usage:   python experiments/run_reference_accuracy.py          (about 10 s)
Outputs: results/reference_accuracy/{runs.csv, sine.csv, summary.txt}
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from analysis_common import DT, run_type  # noqa: E402
from src.rig.rig_data import load_folder, reference_derivatives  # noqa: E402

OUT = ROOT / "results" / "reference_accuracy"
Q = 2 * np.pi / 2048
FC = 20.0                 # rad/s
W_PEND = 5.478


def ref_rate(th: np.ndarray) -> np.ndarray:
    return reference_derivatives(np.column_stack([0 * th, th]))[1][:, 1]


def bandlimited(th: np.ndarray):
    """Band-limited truth (<= FC rad/s) of a recording and its exact derivative (mirror-extended FFT)."""
    m = th.mean()
    x = np.concatenate([th - m, (th - m)[::-1]])
    n = len(x)
    X = np.fft.rfft(x)
    w = 2 * np.pi * np.fft.rfftfreq(n, DT)
    X[w > FC] = 0
    return np.fft.irfft(X, n)[:len(th)] + m, np.fft.irfft(1j * w * X, n)[:len(th)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rms = lambda e, s: float(np.sqrt(np.mean(e[s] ** 2)))  # noqa: E731
    rows = []
    t = np.arange(0, 20, DT)
    for A in (0.05, 0.3):
        th = np.pi + A * np.sin(W_PEND * t)
        true = A * W_PEND * np.cos(W_PEND * t)
        s = slice(500, -500)
        rows.append({"amplitude [rad]": A, "clean error [rad/s]": rms(ref_rate(th) - true, s),
                     "with encoder steps [rad/s]": rms(ref_rate(np.pi + np.round((th - np.pi) / Q) * Q) - true, s)})
    sine = pd.DataFrame(rows)
    sine.to_csv(OUT / "sine.csv", index=False)

    _, runs = load_folder(ROOT / "data" / "rig")
    rows = []
    for r in runs:
        if r.role not in ("train", "test"):
            continue
        tru, vt = bandlimited(r.meas[:, 1])
        vc = ref_rate(tru)
        vq = ref_rate(np.pi + np.round((tru - np.pi) / Q) * Q)
        whole = slice(1000, -1000)
        half = slice(len(vt) // 2, -1000)
        rows.append({"run": r.name, "type": run_type(r.name),
                     "speed RMS, whole [rad/s]": rms(vt, whole), "speed RMS, 2nd half [rad/s]": rms(vt, half),
                     "error, 2nd half [rad/s]": rms(vq - vt, half), "error, whole [rad/s]": rms(vq - vt, whole),
                     "smoothing part, whole [rad/s]": rms(vc - vt, whole), "quantization part, whole [rad/s]": rms(vq - vc, whole),
                     "gain, whole": float(np.dot(vc[whole], vt[whole]) / np.dot(vt[whole], vt[whole])),
                     "mean error, whole [rad/s]": float(np.mean((vq - vt)[whole]))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs.csv", index=False)

    g = df.groupby("type")
    summ = pd.DataFrame({"speed RMS (whole) min-max [rad/s]": g["speed RMS, whole [rad/s]"].agg(lambda v: f"{v.min():.2f}-{v.max():.2f}"),
                         "error (2nd half) min-max [rad/s]": g["error, 2nd half [rad/s]"].agg(lambda v: f"{v.min():.4f}-{v.max():.4f}"),
                         "quantization part min-max": g["quantization part, whole [rad/s]"].agg(lambda v: f"{v.min():.4f}-{v.max():.4f}"),
                         "gain min-max": g["gain, whole"].agg(lambda v: f"{v.min():.4f}-{v.max():.4f}")})
    text = ["Velocity-reference accuracy (README §12.4)", "",
            "Per run type:", summ.to_string(), "",
            "Per run:", df.drop(columns="type").to_string(index=False, float_format=lambda v: f"{v:.4g}"), "",
            "Clean sine at 5.478 rad/s:", sine.to_string(index=False, float_format=lambda v: f"{v:.3g}")]
    (OUT / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
