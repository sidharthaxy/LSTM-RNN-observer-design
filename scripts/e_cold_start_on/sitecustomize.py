"""
Opt-in hook: every Approach E observer built in this Python process (and in any worker or
subprocess that inherits the environment) gets HybridObserverConfig.cold_start = True.

    PYTHONPATH=scripts/e_cold_start_on python experiments/run_shared_benchmark.py --only E

The experiment scripts are unchanged and write to their usual results/ folders, so run them in a
separate worktree when the committed results must be kept. Without this folder on PYTHONPATH,
E is the default (main's) E.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.observers import hybrid_observer as _ho  # noqa: E402

if not getattr(_ho.HybridObserver, "_cold_start_forced", False):
    _init = _ho.HybridObserver.__init__

    def _init_cold_start(self, config=None):  # type: ignore[no-untyped-def]
        cfg = config or _ho.HybridObserverConfig()
        _init(self, dataclasses.replace(cfg, cold_start=True))

    _ho.HybridObserver.__init__ = _init_cold_start  # type: ignore[method-assign]
    _ho.HybridObserver._cold_start_forced = True  # type: ignore[attr-defined]
