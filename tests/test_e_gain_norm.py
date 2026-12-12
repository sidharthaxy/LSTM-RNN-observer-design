"""
Approach E's optional normalization of the instantaneous law (`gain_norm`, off by default).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.observers.hybrid_observer import HybridObserver, HybridObserverConfig
from tests.test_hybrid import _hanging_run

DT = 1e-3


def _terms(obs: HybridObserver, seed: int = 0):
    """(Y, M_hat, e) at a generic state: the regressor and inertia of the observer's own model."""
    rng = np.random.default_rng(seed)
    obs.reset(np.array([0.1, 0.0, np.pi - 0.6, 0.0]))
    obs.q_dot_hat = rng.normal(0.0, 1.0, 2)
    _, M, Y, _, _ = obs._model_terms(np.array([0.7]))
    return Y, M, rng.normal(0.0, 0.05, 2)


def _loop_gain(obs: HybridObserver, Y: np.ndarray, M: np.ndarray) -> np.ndarray:
    """K with d(Phi_hat)/dt = K e under the instantaneous law: M^{-1} Y (gamma s * grad(e)), column by column."""
    def grad(e: np.ndarray) -> np.ndarray:
        return obs._gain_norm_gradient(Y, M, e) if obs.config.gain_norm != "none" else obs.s * (Y.T @ e)
    cols = [np.linalg.solve(M, Y @ (obs.gamma_inst() * obs.s * grad(np.eye(2)[i]))) for i in range(2)]
    return np.column_stack(cols)


def test_gain_norm_is_off_by_default_and_rejects_unknown_values() -> None:
    assert HybridObserverConfig().gain_norm == "none"
    with pytest.raises(ValueError):
        HybridObserver(HybridObserverConfig(gain_norm="sometimes"))  # type: ignore[arg-type]


def test_scale_part_changes_nothing_at_the_reference_scale() -> None:
    a = HybridObserver(HybridObserverConfig(seed=0))
    b = HybridObserver(HybridObserverConfig(seed=0, gain_norm="scale"))
    err_a, _ = _hanging_run(a, 3.0)
    err_b, _ = _hanging_run(b, 3.0)
    assert np.array_equal(err_a, err_b)
    assert np.array_equal(a.theta, b.theta)


def test_inertia_part_changes_nothing_at_the_prior() -> None:
    obs = HybridObserver(HybridObserverConfig(seed=0, gain_norm="inertia"))
    Y, M, e = _terms(obs)
    assert np.allclose(M, np.diag(obs.config.inertia_init), rtol=0, atol=1e-15)
    np.testing.assert_allclose(obs._gain_norm_gradient(Y, M, e), obs.s * (Y.T @ e), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("mode", ["scale", "both"])
def test_scale_part_makes_the_physical_step_independent_of_the_gravity_scale(mode: str) -> None:
    """theta_dot = gamma_inst() s * grad: the same at gravity scale 5 and 30 (gain as the rig sets it)."""
    steps = {}
    for g in (5.0, 30.0):
        obs = HybridObserver(HybridObserverConfig(seed=0, gravity_scale=g, gamma_inst=20.0 * 5.0 / g, gain_norm=mode))
        Y, M, e = _terms(obs)
        steps[g] = obs.gamma_inst() * obs.s * obs._gain_norm_gradient(Y, M, e)
    np.testing.assert_allclose(steps[30.0], steps[5.0], rtol=1e-12, atol=1e-15)


def test_without_scale_part_the_gravity_step_grows_with_the_scale() -> None:
    steps = {}
    for g in (5.0, 30.0):
        obs = HybridObserver(HybridObserverConfig(seed=0, gravity_scale=g, gamma_inst=20.0 * 5.0 / g))
        Y, M, e = _terms(obs)
        steps[g] = obs.gamma_inst() * obs.s * (obs.s * (Y.T @ e))
    G = obs.model.layout.block_slice("G")
    nz = np.abs(steps[5.0][G]) > 0
    np.testing.assert_allclose(steps[30.0][G][nz] / steps[5.0][G][nz], 6.0, rtol=1e-12)


@pytest.mark.parametrize("mode", ["inertia", "both"])
def test_inertia_part_makes_the_loop_gain_independent_of_the_learned_inertia(mode: str) -> None:
    obs = HybridObserver(HybridObserverConfig(seed=0, gain_norm=mode))
    Y, M, _ = _terms(obs)
    M_small = M.copy()
    M_small[1, 1] *= 0.17                       # the rig's learned pendulum inertia against the prior's
    M_small[0, 1] = M_small[1, 0] = 0.05        # and a coupling
    eig = lambda K: np.sort(np.linalg.eigvals(K).real)
    np.testing.assert_allclose(eig(_loop_gain(obs, Y, M_small)), eig(_loop_gain(obs, Y, M)), rtol=1e-9)
    obs.config.gain_norm = "none"               # without it, the smaller inertia raises the loop gain
    assert eig(_loop_gain(obs, Y, M_small))[-1] > 3.0 * eig(_loop_gain(obs, Y, M))[-1]


def test_both_parts_on_learn_as_well_from_the_prior() -> None:
    a = HybridObserver(HybridObserverConfig(seed=0))
    b = HybridObserver(HybridObserverConfig(seed=0, gain_norm="both"))
    err_a, _ = _hanging_run(a, 10.0)
    err_b, _ = _hanging_run(b, 10.0)
    assert np.all(np.isfinite(err_b))
    late = slice(5000, None)
    rms = lambda x: np.sqrt(np.mean(x[late] ** 2, axis=0))
    assert np.all(rms(err_b) <= 1.5 * rms(err_a) + 1e-3)
