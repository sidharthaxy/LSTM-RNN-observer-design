"""
Approach E: hybrid of Approach B (physics-informed LSTM) and Approach D (physics-structured
integral concurrent learning).

Model. Approach D's linear-in-parameters Euler-Lagrange model. Approach B's dissipative friction
LSTM can be added as a residual (`residual=True`; off by default, see the README):

    Phi_hat = M_hat^{-1} (B u - Y_rest(q_hat, q_dot_hat) theta_hat - F_res),
    F_res   = diag(d) q_dot_hat,   d_i = d0_i softplus(phi_F,i + offset) >= 0,

where phi_F is the readout of a continuous-time LSTM on the estimated velocities. The rigid body,
viscous and Coulomb terms stay linear in theta (so integral CL can identify them); the residual can
only dissipate, so the learned model stays passive. The ICL windows do not include the residual.

Three changes relative to Approach D:

1. Own-coordinate inertia freeze. The diagonal inertia M_ii of a joint does not depend on that
   joint's own coordinate. The feature coefficients of M_ii that depend on q_i are fixed at zero.
   Without this, the normalized regression of an unactuated row has the degenerate near-solution
   M_ii proportional to (1 + cos q_i) when the data stay near q_i = pi: the row's inertia vanishes
   there, and its scale becomes arbitrary.

2. Information-weighted blend of the two adaptation laws. For a stack with information matrix
   Omega and cross term c (Omega phi* = c), Approach D pulls phi to the least-squares solution at
   the same rate in every direction (Newton form), which amplifies noise in weakly excited
   directions. Here the pull is damped (Levenberg-Marquardt):

       CL increment:            (Omega + lambda I)^{-1} (c - Omega phi)   = W_s (phi_LS - phi),
       instantaneous gradient:  W_w g,          W_w = lambda (Omega + lambda I)^{-1} = I - W_s.

   Directions with eigenvalue >> lambda are identified by integral CL (Approach D); directions with
   eigenvalue << lambda are left to the instantaneous kinetic-metric law (Approach B), which can
   then run at a much larger gain because the two laws no longer act on the same directions.
   The unactuated rows use the same blend in their normalized coordinates (kappa, psi).

3. No all-or-nothing rank gate. A stack is used once it holds `cl_min_windows` windows; the
   damping replaces the lambda_min threshold.

Everything else is Approach D: the auxiliary filter and feedback of Approach A, the ICL windows
built from a model-free Savitzky-Golay smoother, the two-part stack estimate, the projections and
the change detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple, cast
import numpy as np

from src.adaptation.jacobian_engine import (
    LSTMCache, LSTMWeightLayout, LyapunovAdaptationLaw, lstm_forward, sigmoid,
)
from src.observers.el_linear_model import LinearELModel
from src.observers.pi_icl_observer import PIICLObserver, PIICLObserverConfig
from src.observers.pilstm_network import softplus


@dataclass
class HybridObserverConfig(PIICLObserverConfig):
    # Blend of the instantaneous law (Approach B) and integral CL (Approach D)
    gamma_inst: float = 20.0          # instantaneous gain; acts only on weakly excited directions
    blend: bool = True                # False: Approach D's Newton CL with its rank gate
    lambda_damp: float = 0.01         # lambda: eigenvalue that separates "identified" from "weak"
    leakage: float = 0.0              # sigma [1/s]: pull of the cart's inertia towards its prior, in the weak
                                      # directions only (sigma-modification against drift where the data carry
                                      # no information about the cart; the other blocks have no informative prior)
    freeze_own_inertia: bool = True   # M_ii independent of q_i
    coupling_from_unactuated: bool = False   # the coupling's shape from the unactuated row, its scale from the
                                             # actuated rows (default: the coupling from the actuated rows)
    coupling_min_information: float | None = None   # switch to it once the unactuated stack's information along
                                                    # the coupling reaches this (None: lambda_damp)

    # Cold-start fix. Off by default: E is then exactly the observer on main, and every field below
    # up to the residual is ignored. On: the instantaneous gain is scheduled on each stack's
    # information (held at gamma_inst_min = 0 until the stack holds cl_min_windows windows), the
    # actuated CL holds the coupling while the unactuated row does not pin it, and the leakage
    # terms act outside the gain (so they still act at zero gain).
    cold_start: bool = False
    hold_coupling_in_actuated: bool = True   # when coupling_from_unactuated is True, while stack_U is not usable
                                             # yet, condition actuated CL on the current coupling rather than
                                             # overwriting it (once stack_U is usable the actuated rows identify the
                                             # coupling again, as on main, until the coupled update takes over)

    # Cold-start gain scheduling on gamma_inst (bounded, non-negative, per-stack; cold_start only)
    inst_schedule: Literal["none", "info_ratio", "trace"] = "info_ratio"
    gamma_inst_min: float = 5.0             # minimum instantaneous gain (in config units, scaled with gamma_inst):
                                            # a quarter of gamma_inst while a stack is not usable. 0 freezes E
                                            # until 60 windows (S2 start-up twice as slow); 10 or the full gain
                                            # brings back the rig cold-start divergences
    inst_schedule_power: float = 1.0        # exponent q in s_r^q for info_ratio
    inst_trace_tau_A: float = 10.0          # tau_{Omega,A} for trace scheduling
    inst_trace_tau_U: float = 10.0          # tau_{Omega,U} for trace scheduling
    inst_info_continuous: bool = False      # compute s_r / tr(Omega_r) once len(stack) >= 1 (even before cl_min_windows)
    inst_warmup: Literal["min", "full"] = "min"   # gain of a stack that is not yet usable: gamma_inst_min, or
                                                  # the full gamma_inst (B's law until the stack is usable)
    regressor_norm_nu: float = 0.0          # Ioannou-Sun regressor normalization: g / (1 + nu * ||Y||_F^2)
    weak_prior_leakage: float = 0.0         # sigma_w [1/s] on non-cart-inertia weak directions

    # Optional residual: Approach B's dissipative friction LSTM (no measurable effect in simulation)
    residual: bool = False
    residual_hidden: int = 8
    residual_offset: float = -3.0     # d_i(0) = d0_i softplus(-3) = 0.049 d0_i, as in Approach B
    residual_gate_scale: float = 0.5
    gamma_res_gates: float = 5.0
    gamma_res_out: float = 20.0
    w_bar_res: float = 20.0
    b_c: float = 5.0                  # residual LSTM memory bandwidths [1/s]
    b_h: float = 5.0
    velocity_scale: Tuple[float, ...] | None = None   # residual LSTM input normalization


def damped_step(omega: np.ndarray, cross: np.ndarray, phi: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    (delta, W_w) for one stack: delta = (Omega + lam I)^{-1}(c - Omega phi) is the damped Newton
    direction towards the stack solution, W_w = lam (Omega + lam I)^{-1} projects onto the weakly
    excited directions. delta has no component along the null space of Omega.
    """
    inv = np.linalg.inv(omega + lam * np.eye(omega.shape[0]))
    return inv @ (cross - omega @ phi), lam * inv


class FrozenHybridModel:
    """Frozen acceleration model of a HybridObserver, decoupled from the observer (a twin)."""

    def __init__(self, obs: "HybridObserver") -> None:
        self.model = obs.model
        self.theta = np.copy(obs.theta)
        self.theta_res = np.copy(obs.theta_res)
        self.residual = obs.config.residual
        self.layout = obs.res_layout
        self.L = obs.config.residual_hidden if self.residual else 0
        self.n_mem = 2 * self.L
        self.b_c, self.b_h = obs.config.b_c, obs.config.b_h
        self.v_scale, self.d0, self.offset = obs.v_scale, obs.d0, obs.config.residual_offset

    def evaluate(self, q: np.ndarray, q_dot: np.ndarray, u: np.ndarray, mem: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(acceleration, d mem / dt) with mem = [c_hat, h_hat] of the residual LSTM."""
        m = self.model
        rho, _ = m.rho(q)
        M = m.inertia(self.theta, q, rho)
        tau = m.B @ np.atleast_1d(u) - m.rest_regressor(q, q_dot, u) @ self.theta
        if not self.residual:
            return np.linalg.solve(M, tau), mem
        c_hat, h_hat = mem[: self.L], mem[self.L:]
        cache = lstm_forward(self.theta_res, np.concatenate((self.v_scale * q_dot, h_hat, (1.0,))), c_hat, self.layout)
        tau = tau - self.d0 * softplus(cache.phi + self.offset) * q_dot
        return np.linalg.solve(M, tau), np.concatenate((self.b_c * (cache.c - c_hat), self.b_h * (cache.h - h_hat)))


class HybridObserver(PIICLObserver):
    """Approach E observer. Interface of the other observers: reset(x0), update(y, u, dt)."""

    @property
    def config(self) -> HybridObserverConfig:
        return cast(HybridObserverConfig, self._config)   # __init__ only ever stores a HybridObserverConfig

    def __init__(self, config: HybridObserverConfig | None = None) -> None:
        cfg = config or HybridObserverConfig()
        n, L = cfg.n_coords, cfg.residual_hidden
        self.res_layout = LSTMWeightLayout(n + L + 1, L, n)
        self.res_law = LyapunovAdaptationLaw(self.res_layout, cfg.gamma_res_gates, cfg.gamma_res_out, cfg.w_bar_res)
        self.v_scale = np.ones(n) if cfg.velocity_scale is None else np.asarray(cfg.velocity_scale, dtype=np.float64)
        self.d0 = np.asarray(cfg.inertia_init, dtype=np.float64)
        rng = np.random.default_rng(cfg.seed)
        self.theta_res0 = np.zeros(self.res_layout.n_params)
        self.theta_res0[: self.res_layout.n_gate_params] = rng.normal(0.0, cfg.residual_gate_scale, self.res_layout.n_gate_params)
        self.theta_res = self.theta_res0.copy()
        self.frozen = np.zeros(0, dtype=bool)
        super().__init__(cfg)

    def gamma_inst(self) -> float:
        """Instantaneous gain, kept in step with the gravity units (it acts on the scaled parameters)."""
        return self.config.gamma_inst * self.config.gravity_scale / self.gravity_scale_now

    # ------------------------------------------------------------------ structure
    def _frozen_mask(self) -> np.ndarray:
        """Feature coefficients of M_ii that depend on q_i (fixed at zero)."""
        m, lay = self.model, self.model.layout
        P = lay.n_features
        frozen = np.zeros(lay.n_params, dtype=bool)
        if not self.config.freeze_own_inertia:
            return frozen
        rng = np.random.default_rng(7)
        depends = np.zeros((P, m.n), dtype=bool)
        for _ in range(8):
            depends |= np.abs(m.rho(rng.uniform(-3.0, 3.0, m.n))[1]) > 1e-12
        start = lay.block_slice("M").start
        for e, (i, j) in enumerate(m.entries):
            if i == j:
                frozen[start + e * P + np.flatnonzero(depends[:, i])] = True
        return frozen

    def _structural_support(self) -> np.ndarray:
        support = super()._structural_support()
        self.frozen = self._frozen_mask()
        self.leak_mask = np.zeros(self.model.layout.n_params)
        lay, P = self.model.layout, self.model.layout.n_features
        for e, (i, j) in enumerate(self.model.entries):        # inertia of the cyclic (cart) coordinates only
            if i == j and self.model.cyclic[i]:
                self.leak_mask[lay.block_slice("M").start + e * P: lay.block_slice("M").start + (e + 1) * P] = 1.0
        support[:, self.frozen] = False                 # frozen parameters enter no stack
        self.metric = self.metric.copy()
        self.metric[self.frozen] = 0.0                  # and are not moved by the inertia projection
        return support

    # ------------------------------------------------------------------ state handling
    def reset(self, initial_state: np.ndarray | None = None, reset_weights: bool = True) -> None:
        super().reset(initial_state, reset_weights)
        L = self.config.residual_hidden
        self.c_res, self.h_res = np.zeros(L), np.zeros(L)
        if reset_weights:
            self.theta_res = self.theta_res0.copy()
        self.residual_force = np.zeros(self.config.n_coords)
        self._residual_power = 0.0
        self._hkey: Tuple[int, ...] | None = None
        self._A: Tuple[np.ndarray, np.ndarray] | None = None
        self._U: List[Tuple[np.ndarray, np.ndarray] | None] = []
        self._OmA_raw: np.ndarray | None = None
        self._OmU_raw: List[np.ndarray | None] = []
        self._sA_raw: float = 0.0
        self._trA_raw: float = 0.0
        self.coupled_steps = 0            # steps that took the coupling from the unactuated row

    def frozen_model(self) -> FrozenHybridModel:
        return FrozenHybridModel(self)

    def residual_power(self) -> float:
        """q_dot_hat^T F_res >= 0: the residual can only dissipate."""
        return self._residual_power

    # ------------------------------------------------------------------ model
    def _residual(self) -> Tuple[np.ndarray, np.ndarray, LSTMCache | None]:
        """(F_res, dF_res/dphi_F (diagonal), LSTM cache)."""
        n = self.config.n_coords
        if not self.config.residual:
            return np.zeros(n), np.zeros(n), None
        zeta = np.concatenate((self.v_scale * self.q_dot_hat, self.h_res, (1.0,)))
        cache = lstm_forward(self.theta_res, zeta, self.c_res, self.res_layout)
        z = cache.phi + self.config.residual_offset
        return self.d0 * softplus(z) * self.q_dot_hat, self.d0 * sigmoid(z) * self.q_dot_hat, cache

    def _model_terms(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LSTMCache | None]:
        """(Phi_hat, M_hat, Y(q_hat, q_dot_hat, Phi_hat), dF_res/dphi_F, cache)."""
        m = self.model
        blocks = m.regressors(self.q_hat, self.q_dot_hat, None, u)
        rho, _ = m.rho(self.q_hat)
        M = m.inertia(self.theta, self.q_hat, rho)
        Y = m._assemble(blocks["cor"], blocks, True)
        F_res, gain, cache = self._residual()
        phi_hat = np.linalg.solve(M, m.B @ u - Y @ self.theta - F_res)
        acc = (m._E_times(phi_hat)[:, :, None] * rho[None, None, :]).reshape(m.n, -1)
        Y[:, : acc.shape[1]] += acc
        self.residual_force = F_res
        self._residual_power = float(self.q_dot_hat @ F_res)
        return phi_hat, M, Y, gain, cache

    # ------------------------------------------------------------------ blend
    def _refresh_stacks(self) -> None:
        """Cache Omega and the cross terms of every stack (recomputed only when a stack changes)."""
        key = tuple(st.version for st in self.stacks)
        if key == self._hkey:
            return
        self._hkey = key
        n_min = self.config.cl_min_windows
        st = self.stack_A
        self._OmA_raw = st.information_matrix() if len(st) > 0 else None
        if self._OmA_raw is not None:
            w = np.linalg.eigvalsh(self._OmA_raw)
            lam = self.config.lambda_damp
            self._sA_raw = float(np.clip(np.mean(w / (w + lam)), 0.0, 1.0))
            self._trA_raw = max(float(np.sum(w)), 0.0)
        else:
            self._sA_raw = 0.0
            self._trA_raw = 0.0
        self._A = (self._OmA_raw, st.cross_term()) if (self._OmA_raw is not None and len(st) >= n_min) else None
        self._U = []
        self._OmU_raw = []
        for u in self.unact:
            om_u = u.stack.information_matrix() if len(u.stack) > 0 else None
            self._OmU_raw.append(om_u)
            if len(u.stack) < n_min:
                self._U.append(None)
                continue
            R = u.stack.data_matrix()
            self._U.append((R.T @ R, R.T @ u.stack.targets()))

    def _schedule_gain(self, metric: float, tau: float, gamma_min: float, gamma_max: float) -> float:
        """Map stack information metric (s_r in [0, 1] or tr(Omega_r) >= 0) to bounded [gamma_min, gamma_max]."""
        cfg = self.config
        if cfg.inst_schedule == "info_ratio":
            s_r = float(np.clip(metric, 0.0, 1.0))
            return gamma_min + (gamma_max - gamma_min) * (s_r ** cfg.inst_schedule_power)
        if cfg.inst_schedule == "trace":
            tr = max(metric, 0.0)
            frac = 1.0 if (tau <= 0.0 and tr > 0.0) else (tr / (tr + tau) if tau > 0.0 else 0.0)
            return gamma_min + (gamma_max - gamma_min) * frac
        return gamma_max

    def _row_gains(self, phi: np.ndarray, s_A_override: float | None = None,
                   s_U_overrides: List[float | None] | None = None) -> Tuple[float, List[float], float]:
        """Compute bounded (gamma_A, [gamma_U_i, ...], gamma_min_eff) for the current stack state."""
        cfg = self.config
        scale = cfg.gravity_scale / self.gravity_scale_now
        gamma_max = cfg.gamma_inst * scale
        if not cfg.cold_start or cfg.inst_schedule == "none":
            return gamma_max, [gamma_max] * len(self.unact), gamma_max
        gamma_min = float(np.clip(cfg.gamma_inst_min * scale, 0.0, gamma_max))
        self._refresh_stacks()
        lam = cfg.lambda_damp

        # Actuated row
        active_A = (self._A is not None) or (cfg.inst_info_continuous and self._OmA_raw is not None)
        warm = gamma_max if cfg.inst_warmup == "full" else gamma_min
        if not active_A:
            gamma_A = warm
        elif cfg.inst_schedule == "info_ratio":
            s_A = self._sA_raw if s_A_override is None else s_A_override
            gamma_A = self._schedule_gain(s_A, 0.0, gamma_min, gamma_max)
        else:
            gamma_A = self._schedule_gain(self._trA_raw, cfg.inst_trace_tau_A, gamma_min, gamma_max)

        # Unactuated rows
        gammas_U: List[float] = []
        for idx_u, (u, cached, om_raw) in enumerate(zip(self.unact, self._U, self._OmU_raw)):
            active_U = (cached is not None) or (cfg.inst_info_continuous and om_raw is not None)
            if not active_U:
                gammas_U.append(warm)
                continue
            if phi[u.col_J] <= 0.0:
                gammas_U.append(gamma_min)
                continue
            ov = None if s_U_overrides is None else s_U_overrides[idx_u]
            if cfg.inst_schedule == "info_ratio":
                if ov is not None:
                    s_U = ov
                else:
                    assert om_raw is not None
                    T = self._reduction(u, phi)
                    w = np.linalg.eigvalsh(T.T @ om_raw @ T)
                    s_U = float(np.clip(np.mean(w / (w + lam)), 0.0, 1.0))
                gammas_U.append(self._schedule_gain(s_U, 0.0, gamma_min, gamma_max))
            else:
                assert om_raw is not None
                T = self._reduction(u, phi)
                tr_U = max(float(np.trace(T.T @ om_raw @ T)), 0.0)
                gammas_U.append(self._schedule_gain(tr_U, cfg.inst_trace_tau_U, gamma_min, gamma_max))
        return gamma_A, gammas_U, gamma_min

    def information_ratios(self) -> Dict[str, float]:
        """Per stack: scalar information ratio s_r = tr(W_{s,r}) / p_r in [0, 1] (0 when stack is not active)."""
        self._refresh_stacks()
        lam, out = self.config.lambda_damp, {}
        phi = self.theta / self.s
        active_A = (self._A is not None) or (self.config.inst_info_continuous and self._OmA_raw is not None)
        out["actuated"] = self._sA_raw if active_A else 0.0
        for u, cached, om_raw in zip(self.unact, self._U, self._OmU_raw):
            active_U = (cached is not None) or (self.config.inst_info_continuous and om_raw is not None)
            if not active_U or phi[u.col_J] <= 0.0 or om_raw is None:
                out[f"row {u.row} (normalized)"] = 0.0
            else:
                T = self._reduction(u, phi)
                w = np.linalg.eigvalsh(T.T @ om_raw @ T)
                out[f"row {u.row} (normalized)"] = float(np.clip(np.mean(w / (w + lam)), 0.0, 1.0))
        return out

    def effective_gamma_inst(self) -> Dict[str, float]:
        """Per stack: effective instantaneous gain gamma_eff,r(Omega_r) (gravity-scaled)."""
        gamma_A, gammas_U, _ = self._row_gains(self.theta / self.s)
        out = {"actuated": gamma_A}
        for u, g_u in zip(self.unact, gammas_U):
            out[f"row {u.row} (normalized)"] = g_u
        return out

    def information_weights(self) -> Dict[str, np.ndarray]:
        """Per stack: eigenvalues of W_s = Omega (Omega + lambda I)^{-1}, the share given to integral CL."""
        self._refresh_stacks()
        lam, out = self.config.lambda_damp, {}
        if self._A is not None:
            w = np.linalg.eigvalsh(self._A[0])
            out["actuated"] = w / (w + lam)
        phi = self.theta / self.s
        for u, cached in zip(self.unact, self._U):
            if cached is None:
                continue
            T = self._reduction(u, phi)
            w = np.linalg.eigvalsh(T.T @ cached[0] @ T)
            out[f"row {u.row} (normalized)"] = w / (w + lam)
        return out

    @staticmethod
    def _reduction(u, phi: np.ndarray) -> np.ndarray:
        """T with X = R T: column 0 combines the shared columns with the current phi, the rest select the own columns."""
        T = np.zeros((u.cols.size, 1 + u.own.size))
        T[u.shared, 0] = phi[u.shared_cols]
        T[u.own, 1 + np.arange(u.own.size)] = 1.0
        return T

    def _coupled_update(self, phi: np.ndarray, grad: np.ndarray, dt: float,
                        leak: np.ndarray | None = None) -> np.ndarray | None:
        """
        Blend with the coupling taken from the unactuated row (`coupling_from_unactuated`). With
        p = (phi_N, phi_J, psi): phi_N the actuated-only columns, phi_J the row's leading inertia,
        psi = phi_c / phi_J ALL its other columns (shared coupling included),
          * the unactuated stack gives psi (the coupling-to-inertia ratios and the row's own terms),
          * the actuated stack, with its shared columns written as phi_J psi_shared, gives (phi_N, phi_J).
        Both are linear least-squares problems, each blended as in `_blended_update`. Returns None
        (use `_blended_update`) until both stacks are usable. One unactuated row.
        """
        cfg = self.config
        if len(self.unact) != 1 or self._A is None or self._U[0] is None:
            return None
        u, (Om_u, c_u) = self.unact[0], self._U[0]
        if phi[u.col_J] <= 0.0:
            return None
        # Only once the unactuated row pins the coupling: information along the current coupling
        # direction, with the row's own columns eliminated (Schur complement). Without cart motion
        # (free swings) it is ~1e-12 and the actuated rows keep the coupling (`_blended_update`).
        sh, own = u.shared, u.own
        psi_sh = phi[u.cols[sh]] / phi[u.col_J]
        nrm = float(np.linalg.norm(psi_sh))
        if nrm == 0.0:
            return None
        S = Om_u[np.ix_(sh, sh)] - Om_u[np.ix_(sh, own)] @ np.linalg.pinv(Om_u[np.ix_(own, own)]) @ Om_u[np.ix_(own, sh)]
        v = psi_sh / nrm
        min_info = cfg.lambda_damp if cfg.coupling_min_information is None else cfg.coupling_min_information
        if float(v @ S @ v) < min_info:
            return None
        lam, g = cfg.lambda_damp, dt * cfg.gamma_cl
        step = g / (1.0 + g)
        cA = self.cols_A
        notsh = np.setdiff1d(np.arange(cA.size), u.shared_in_A)
        phi_J = phi[u.col_J]
        psi = phi[u.cols] / phi_J
        T = np.zeros((cA.size, notsh.size + 1))           # phi_A = T x,  x = (phi_N, phi_J)
        T[notsh, np.arange(notsh.size)] = 1.0
        T[u.shared_in_A, -1] = psi[u.shared]
        x = np.concatenate((phi[cA[notsh]], [phi_J]))
        d_x, W_x = damped_step(T.T @ self._A[0] @ T, T.T @ self._A[1], x, lam)
        d_psi, W_psi = damped_step(Om_u, c_u, psi, lam)
        if cfg.cold_start:
            s_x = 1.0 - float(np.trace(W_x)) / W_x.shape[0]
            s_psi = 1.0 - float(np.trace(W_psi)) / W_psi.shape[0]
            gamma_A, gammas_U, gamma_min = self._row_gains(phi, s_A_override=s_x, s_U_overrides=[s_psi])
            gamma_U = gammas_U[0]
        # instantaneous law on the weak directions of p: map grad to p, project, step
        idx = np.concatenate((cA[notsh], [u.col_J], u.cols))
        n_x = x.size
        J = np.zeros((idx.size, idx.size))                # d phi[idx] / d p
        J[:n_x, :n_x] = np.eye(n_x)
        J[n_x:, n_x - 1] = psi
        J[n_x:, n_x:] = phi_J * np.eye(psi.size)
        g_p = np.linalg.solve(J, grad[idx])
        g_p[:n_x] = W_x @ g_p[:n_x]
        g_p[n_x:] = W_psi @ g_p[n_x:]
        if leak is not None and np.any(leak != 0.0):
            l_p = np.linalg.solve(J, leak[idx])
            l_p[:n_x] = W_x @ l_p[:n_x]
            l_p[n_x:] = W_psi @ l_p[n_x:]
            leak_rest = leak
        else:
            l_p = np.zeros_like(g_p)
            leak_rest = None
        rest = np.ones(phi.size, dtype=bool)
        rest[idx] = False
        phi = phi.copy()
        if cfg.cold_start:
            phi[rest] -= dt * (gamma_min * grad[rest] + (0.0 if leak_rest is None else leak_rest[rest]))
            x = x - dt * (gamma_A * g_p[:n_x] + l_p[:n_x]) + step * d_x
            psi = psi - dt * (gamma_U * g_p[n_x:] + l_p[n_x:]) + step * d_psi
        else:                                             # main: leakage already folded into grad
            phi[rest] -= dt * self.gamma_inst() * grad[rest]
            x = x - dt * self.gamma_inst() * g_p[:n_x] + step * d_x
            psi = psi - dt * self.gamma_inst() * g_p[n_x:] + step * d_psi
        if x[-1] * self.s[u.col_J] <= cfg.eps_M:          # inadmissible inertia: keep the old scale
            x[-1] = phi_J
        phi[cA[notsh]] = x[:-1]
        phi[u.col_J] = x[-1]
        phi[u.cols] = x[-1] * psi
        return phi

    def _blended_update(self, phi: np.ndarray, grad: np.ndarray, dt: float,
                        leak: np.ndarray | None = None) -> np.ndarray:
        cfg = self.config
        lam = cfg.lambda_damp
        if cfg.coupling_from_unactuated:
            self._refresh_stacks()
            out = self._coupled_update(phi, grad, dt, leak=leak)
            if out is not None:
                self.coupled_steps += 1
                return out
        g = dt * cfg.gamma_cl
        step = g / (1.0 + g)
        self._refresh_stacks()
        cA = self.cols_A
        cl_A_cols = cA
        d_A = None
        s_A_ov: float | None = None
        leak_w = np.zeros_like(phi) if leak is None else leak.copy()
        if self._A is not None:
            d_A_full, W_w = damped_step(self._A[0], self._A[1], phi[cA], lam)
            grad[cA] = W_w @ grad[cA]
            if np.any(leak_w[cA] != 0.0):
                leak_w[cA] = W_w @ leak_w[cA]
            s_A_ov = 1.0 - float(np.trace(W_w)) / W_w.shape[0]
            held = [u for u, cached in zip(self.unact, self._U) if cached is None]   # stack_U not ready yet
            if cfg.cold_start and cfg.coupling_from_unactuated and cfg.hold_coupling_in_actuated and held:
                pairs = [(int(ia), int(ic)) for u in held for ia, ic in zip(u.shared_in_A, u.cols[u.shared])]
                sh_in_A = np.array([p[0] for p in pairs], dtype=int)
                sh_cols = np.array([p[1] for p in pairs], dtype=int)
                notsh = np.setdiff1d(np.arange(cA.size), sh_in_A)
                cl_A_cols = cA[notsh]
                Om_N = self._A[0][np.ix_(notsh, notsh)]
                c_N = self._A[1][notsh] - self._A[0][np.ix_(notsh, sh_in_A)] @ phi[sh_cols]
                d_A, _ = damped_step(Om_N, c_N, phi[cl_A_cols], lam)
            else:
                d_A = d_A_full
        increments = []
        s_U_ovs: List[float | None] = []
        for u, cached in zip(self.unact, self._U):
            if cached is None or phi[u.col_J] <= 0.0:
                s_U_ovs.append(None)
                continue
            own = u.cols[u.own]
            idx = np.concatenate(([u.col_J], own))
            T = self._reduction(u, phi)
            kappa = 1.0 / phi[u.col_J]
            sol = np.concatenate(([kappa], phi[own] * kappa))
            d_sol, W_w = damped_step(T.T @ cached[0] @ T, T.T @ cached[1], sol, lam)
            s_U_ovs.append(1.0 - float(np.trace(W_w)) / W_w.shape[0])
            # phi = (1 / kappa, psi / kappa): map the weak-direction projector to phi coordinates
            J = np.eye(sol.size) / kappa
            J[0, 0] = -1.0 / kappa ** 2
            J[1:, 0] = -sol[1:] / kappa ** 2
            grad[idx] = J @ W_w @ np.linalg.solve(J, grad[idx])
            if np.any(leak_w[idx] != 0.0):
                leak_w[idx] = J @ W_w @ np.linalg.solve(J, leak_w[idx])
            increments.append((u, own, d_sol))
        if cfg.cold_start:
            gamma_A, gammas_U, gamma_min = self._row_gains(phi, s_A_override=s_A_ov, s_U_overrides=s_U_ovs)
            gamma_vec = np.full(phi.size, gamma_min)
            gamma_vec[cA] = gamma_A
            for u, g_u in zip(self.unact, gammas_U):
                gamma_vec[u.col_J] = g_u
                gamma_vec[u.cols[u.own]] = g_u
            phi = phi - dt * (gamma_vec * grad + leak_w)           # instantaneous law + weak-direction leakage
        else:
            phi = phi - dt * self.gamma_inst() * grad              # instantaneous law, weak directions (main)
        if d_A is not None:
            phi[cl_A_cols] = phi[cl_A_cols] + step * d_A            # integral CL, identified directions
        for u, own, d_sol in increments:
            if phi[u.col_J] <= 0.0:
                continue
            kappa = 1.0 / phi[u.col_J]
            kappa_new = kappa + step * d_sol[0]
            if kappa_new > 0.0 and self.s[u.col_J] / kappa_new > cfg.eps_M:
                phi[own] = (phi[own] * kappa + step * d_sol[1:]) / kappa_new
                phi[u.col_J] = 1.0 / kappa_new
        return phi

    # ------------------------------------------------------------------ one step
    def _euler_step(self, y: np.ndarray, u: np.ndarray, dt: float) -> None:
        cfg = self.config
        a, k_r = cfg.alpha, cfg.k_r
        q_tilde = y - self.q_hat
        eta = self.p_f - (a + k_r) * q_tilde
        e = q_tilde + self.nu
        phi_hat, M, Y, gain, cache = self._model_terms(u)
        chi = -(3.0 * a + k_r) * eta + self.chi_x1_coeff * q_tilde - self.nu
        robust = cfg.k_s * (np.tanh(e / cfg.tanh_eps) if cfg.sign_mode == "tanh" else np.sign(e))

        d_qd = phi_hat + robust + chi
        d_p = -(k_r + 2.0 * a) * self.p_f - self.nu + ((a + k_r) ** 2 + 1.0) * q_tilde
        d_nu = self.p_f - a * self.nu - (a + k_r) * q_tilde
        self.q_hat = self.q_hat + dt * self.q_dot_hat
        self.q_dot_hat = self.q_dot_hat + dt * d_qd
        self.p_f = self.p_f + dt * d_p
        self.nu = self.nu + dt * d_nu

        if cache is not None:
            if cfg.adapt:
                # kinetic metric: Phi'_F^T M_hat e = (d phi_F / d theta_F)^T (-e * dF_res/dphi_F)
                self.theta_res = self.theta_res + dt * self.res_law.theta_dot(self.theta_res, cache, -e * gain)
                self.res_law.enforce_bound(self.theta_res)
            self.c_res = self.c_res + dt * cfg.b_c * (cache.c - self.c_res)
            self.h_res = self.h_res + dt * cfg.b_h * (cache.h - self.h_res)

        if cfg.adapt and not cfg.cold_start:                        # main, unchanged
            phi = self.theta / self.s
            grad = self.s * (Y.T @ e)                               # gradient of the kinetic metric
            if cfg.leakage > 0.0:                                   # projected onto the weak directions below
                grad = grad + (cfg.leakage / self.gamma_inst()) * self.leak_mask * (phi - self.phi0)
            grad[self.frozen] = 0.0
            if cfg.cl_enabled and cfg.blend:
                phi = self._blended_update(phi, grad, dt)
            else:
                phi = phi - dt * self.gamma_inst() * grad
                if cfg.cl_enabled:
                    phi_H, mask = self.stack_estimate()             # Approach D: Newton CL behind a rank gate
                    if phi_H is not None:
                        g = dt * cfg.gamma_cl
                        phi[mask] = (phi[mask] + g * phi_H[mask]) / (1.0 + g)
            self.theta = phi * self.s
            self.theta[self.frozen] = 0.0
            self._project()
        elif cfg.adapt:                                             # cold-start fix
            phi = self.theta / self.s
            grad = self.s * (Y.T @ e)
            if cfg.regressor_norm_nu > 0.0:
                grad = grad / (1.0 + cfg.regressor_norm_nu * float(np.sum(Y * Y)))
            grad[self.frozen] = 0.0
            leak = np.zeros_like(phi)
            if cfg.leakage > 0.0:
                leak = leak + cfg.leakage * self.leak_mask * (phi - self.phi0)
            if cfg.weak_prior_leakage > 0.0:
                leak = leak + cfg.weak_prior_leakage * (1.0 - self.leak_mask) * (phi - self.phi0)
            leak[self.frozen] = 0.0
            if cfg.cl_enabled and cfg.blend:
                phi = self._blended_update(phi, grad, dt, leak=leak)
            else:
                phi = phi - dt * (self.gamma_inst() * grad + leak)
                if cfg.cl_enabled:
                    phi_H, mask = self.stack_estimate()             # Approach D: Newton CL behind a rank gate
                    if phi_H is not None:
                        g = dt * cfg.gamma_cl
                        phi[mask] = (phi[mask] + g * phi_H[mask]) / (1.0 + g)
            self.theta = phi * self.s
            self.theta[self.frozen] = 0.0
            self._project()
        self.phi_hat, self.M_hat, self.e = phi_hat, M, e


__all__ = ["HybridObserver", "HybridObserverConfig", "FrozenHybridModel", "damped_step", "LinearELModel"]
