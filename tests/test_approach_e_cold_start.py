"""Tests for HybridObserver cold-start information-scheduled gain and invariants."""

from __future__ import annotations

import numpy as np

from src.benchmark.models import make_observer
from src.benchmark.scenarios import s1_hanging_two_sine
from src.observers.hybrid_observer import HybridObserver, HybridObserverConfig


def _check_structural_invariants(obs: HybridObserver) -> None:
    eps_M = obs.config.eps_M
    rho_grid = obs.model.grid_features(obs.model.angle_grid(72))
    lmin, _, _ = obs.model.min_inertia_eigenvalue(obs.theta, rho_grid)
    assert lmin >= eps_M - 1e-10
    lay = obs.model.layout
    for blk in ("Fv", "Fc", "Fu"):
        sl = lay.block_slice(blk)
        if sl.stop > sl.start:
            assert np.all(obs.theta[sl] >= -1e-12)
    if obs.config.freeze_own_inertia:
        angles = np.linspace(-np.pi, np.pi, 17)
        M22 = [float(obs.model.inertia(obs.theta, np.array([0.0, th]))[1, 1]) for th in angles]
        assert np.allclose(M22, M22[0], atol=1e-12)


def test_default_e_is_main() -> None:
    """The fix is opt-in: the default E has it off and reports the unscheduled gain."""
    data = s1_hanging_two_sine(seed=0)
    obs = make_observer("E", data, seed=0)
    assert isinstance(obs, HybridObserver)
    assert obs.config.cold_start is False
    g = obs.effective_gamma_inst()
    assert g["actuated"] == obs.gamma_inst() and g["row 1 (normalized)"] == obs.gamma_inst()


def test_default_info_ratio_schedule_bounds_and_monotonicity() -> None:
    data = s1_hanging_two_sine(seed=0)
    obs = make_observer("E", data, seed=0, cold_start=True)
    assert isinstance(obs, HybridObserver)
    cfg = obs.config
    assert cfg.cold_start is True
    assert cfg.inst_schedule == "info_ratio"
    assert cfg.gamma_inst_min == 0.0
    assert cfg.inst_schedule_power == 1.0
    assert cfg.hold_coupling_in_actuated is True

    # Empty memory: ratio == 0, effective gain == gamma_min
    s_map = obs.information_ratios()
    g_map = obs.effective_gamma_inst()
    assert s_map["actuated"] == 0.0 and s_map["row 1 (normalized)"] == 0.0
    assert g_map["actuated"] == 0.0 and g_map["row 1 (normalized)"] == 0.0

    # Schedule monotonicity over s in [0, 1] and trace in [0, inf)
    gmin = cfg.gamma_inst_min
    gmax = obs._row_gains(obs.theta / obs.s)[0]  # scaled max when testing _schedule_gain directly
    g_hi = cfg.gamma_inst
    gains = [obs._schedule_gain(s, 0.0, gmin, g_hi) for s in (0.0, 0.2, 0.5, 0.8, 1.0)]
    assert all(gmin <= g <= g_hi + 1e-12 for g in gains)
    assert gains == sorted(gains)
    assert np.isclose(gains[0], 0.0)
    assert np.isclose(gains[-1], g_hi)
    assert gmax >= 0.0

    # Trace scheduling bounds
    cfg_tr = HybridObserverConfig(cold_start=True, inst_schedule="trace", gamma_inst=20.0, gamma_inst_min=0.5, inst_trace_tau_A=50.0)
    obs_tr = HybridObserver(cfg_tr)
    assert np.isclose(obs_tr._schedule_gain(0.0, 50.0, 0.5, 20.0), 0.5)
    assert np.isclose(obs_tr._schedule_gain(50.0, 50.0, 0.5, 20.0), 10.25)
    assert obs_tr._schedule_gain(1e9, 50.0, 0.5, 20.0) <= 20.0 + 1e-12


def test_zero_gamma_min_with_inertia_leakage_has_no_division_by_zero() -> None:
    data = s1_hanging_two_sine(seed=0)
    obs = make_observer(
        "E", data, seed=0,
        inertia_leakage=1.0,
        coupling_from_pendulum=True,
        cold_start=True,
    )
    assert isinstance(obs, HybridObserver)
    obs.reset(np.array([data.meas[0, 0], 0.0, data.meas[0, 1], 0.0]))
    mgl_init = obs.physical_parameters()["mgl"]
    # Step 200 times while memory is empty -> gamma_eff == 0.0, leakage == 1.0
    for k in range(200):
        est = obs.update(np.array([0.0, 0.0]), 0.0, 0.001)
        assert np.all(np.isfinite(est))
    # Prior leakage acts on cart inertia (m11) only, leaving mgl uncorrupted
    assert np.isclose(obs.physical_parameters()["mgl"], mgl_init, atol=1e-9)
    _check_structural_invariants(obs)


def test_cold_start_no_m12_corruption_and_invariants_on_noisy_balancing() -> None:
    rng = np.random.default_rng(42)
    dt = 0.001
    N = 4000
    data = s1_hanging_two_sine(seed=0)
    obs = make_observer(
        "E", data, seed=0,
        gravity_scale=9.81 / 0.3,
        inertia_leakage=1.0,
        inertia_margin=0.02,
        change_detection=False,
        coupling_from_pendulum=True,
        learn_gravity_scale=True,
        cold_start=True,
    )
    assert isinstance(obs, HybridObserver)
    obs.reset(np.array([0.0, 0.0, 0.0, 0.0]))
    mgl_init = obs.physical_parameters()["mgl"]
    I_init = obs.physical_parameters()["I+ml^2"]

    # Noisy upright balancing excitation (pushes stack_A full while stack_U has ~0 excitation)
    t = np.arange(N) * dt
    u_cmd = 0.4 * np.sin(2.0 * np.pi * 1.5 * t)
    for k in range(N):
        y = np.array([0.005 * np.sin(2.0 * np.pi * 1.5 * t[k]) + rng.normal(0.0, 3e-4),
                      rng.normal(0.0, 1.5e-3)])
        est = obs.update(y, float(u_cmd[k]), dt)
        assert np.all(np.isfinite(est))
        assert np.max(np.abs(est)) < 100.0
    _check_structural_invariants(obs)
    # Coupling not overwritten by actuated CL while stack_U is unready: pendulum I and mgl stay near initial
    pp_end = obs.physical_parameters()
    assert abs(pp_end["mgl"] - mgl_init) / max(abs(mgl_init), 1e-9) < 0.05
    assert abs(pp_end["I+ml^2"] - I_init) / max(abs(I_init), 1e-9) < 0.15


def test_cyclic_x_shift_invariance_with_cold_start_fix() -> None:
    data = s1_hanging_two_sine(seed=1)
    obs_a = make_observer("E", data, seed=1, inertia_leakage=0.5, coupling_from_pendulum=True, cold_start=True)
    obs_b = make_observer("E", data, seed=1, inertia_leakage=0.5, coupling_from_pendulum=True, cold_start=True)
    assert isinstance(obs_a, HybridObserver) and isinstance(obs_b, HybridObserver)

    shift = 0.75
    x0 = np.array([data.meas[0, 0], 0.0, data.meas[0, 1], 0.0])
    obs_a.reset(x0)
    obs_b.reset(x0 + np.array([shift, 0.0, 0.0, 0.0]))

    ests_a = np.zeros((1500, 4))
    ests_b = np.zeros((1500, 4))
    for k in range(1500):
        y = data.meas[k]
        u = float(data.u[k])
        ests_a[k] = obs_a.update(y, u, 0.001)
        ests_b[k] = obs_b.update(y + np.array([shift, 0.0]), u, 0.001)

    assert np.allclose(ests_b[:, 0] - shift, ests_a[:, 0], atol=1e-8)
    assert np.allclose(ests_b[:, 1:], ests_a[:, 1:], atol=1e-8)
    assert np.allclose(obs_a.theta, obs_b.theta, atol=1e-8)
