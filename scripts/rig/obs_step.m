function [est, flag] = obs_step(x_m, ang_logged, u_prev_V, p)
%#eml
% OBS_STEP  Frozen Approach-E observer, one 1 ms step, for an Embedded MATLAB Function block.
%
% Inputs (all from the rig model, at 1 kHz):
%   x_m         cart position [m] from the Feedback encoder block
%   ang_logged  pendulum angle [rad] from the Feedback encoder block (reads pi hanging)
%   u_prev_V    total command into the Feedback DAC block [V] (excitation + controller) of the
%               PREVIOUS step: in Simulink, feed it through a Unit Delay block (sample time 0.001)
%   p           17x1 model parameters (frozen_e_params.m, a Constant block with value p_obs)
% Outputs:
%   est (4x1), in the rig's logged units:
%       [x_hat; x_dot_hat; angle_hat_logged; angle_dot_hat_logged]   [m; m/s; rad; rad/s]
%   flag, a sum of codes (0 = normal):
%       1  an input (x, angle or command) is NaN or Inf: last good estimate held, no update
%       2  a parameter is NaN or Inf, or det M <= 1e-6: last good estimate held, no update
%       4  the update produced NaN or Inf: the state is rolled back, last good estimate held
%       8  diagnostic only: the C library's tanh returned NaN for this step's command term
%          (the cause of the NaN on 26 Nov 2026); the estimate does not use the library tanh
%
% The output is the estimate BEFORE this step's update. Simulink treats an Embedded MATLAB block as
% direct feedthrough, so when the estimate feeds a controller whose output is the command, the
% command must reach this block through a Unit Delay: that breaks the algebraic loop, and the update
% then uses the previous step's command (a 1 ms delay). Mirrors scripts/rig/frozen_observer.py
% (FrozenObserver with delay=True) to about 1e-12.
%
% 26 Nov 2026: the R2009a Real-Time Windows Target build (Open Watcom C library) returned NaN from
% tanh(z) for an argument just below 64 (z = 8 u / 0.05 with u = 0.399 V), while MATLAB and Python
% return 1. tanh is therefore computed here by tanh_safe, from exp(-2|z|), which cannot overflow.

persistent q1 q2 qd1 qd2 pf1 pf2 nu1 nu2 est_last
dt = 0.001;
alpha = 4.0;  k_r = 8.0;  k_s = 0.2;
n_per_v = 8.0;  vc1 = 0.01;  vc2 = 0.05;  u_eps = 0.05;

flag = 0;
est = zeros(4, 1);

% rig -> model convention: theta = 2 pi - logged angle (logged = pi hanging, opposite direction)
y1 = x_m;
y2 = 2.0 * pi - ang_logged;
u_N = n_per_v * u_prev_V;

% ---- inputs and parameters must be finite
in_bad = bad(y1) || bad(y2) || bad(u_N);
if in_bad
    flag = flag + 1;
end
p_bad = false;
for i = 1:17
    if bad(p(i))
        p_bad = true;
    end
end

if isempty(q1)
    if in_bad                        % never initialise from an invalid sample
        return;                      % est = 0, flag = 1
    end
    q1 = y1;  q2 = y2;  qd1 = 0.0;  qd2 = 0.0;
    pf1 = 0.0;  pf2 = 0.0;  nu1 = 0.0;  nu2 = 0.0;
    est_last = [y1; 0.0; 2.0 * pi - y2; 0.0];
end

est(1) = q1;
est(2) = qd1;
est(3) = 2.0 * pi - q2;
est(4) = -qd2;

% diagnostic: does the C library's tanh misbehave on this step's command term?
if ~bad(u_N)
    if bad(tanh(u_N / u_eps))
        flag = flag + 8;
    end
end

% ---- model acceleration Phi(q_hat, q_dot_hat, u)
c = cos(q2);  s = sin(q2);
m11 = p(1) + p(2) * c + p(3) * s;
m12 = p(4) + p(5) * c + p(6) * s;
m22 = p(7) + p(8) * c + p(9) * s;
detM = m11 * m22 - m12 * m12;
if p_bad || bad(detM) || detM <= 1e-6
    p_bad = true;
    flag = flag + 2;
end
if in_bad || p_bad
    est = est_last;                  % bad input or parameters: hold, do not update
    return;
end

d11 = -p(2) * s + p(3) * c;
d12 = -p(5) * s + p(6) * c;
d22 = -p(8) * s + p(9) * c;
cor1 = (d11 * qd1 + d12 * qd2) * qd2;
cor2 = (d12 * qd1 + d22 * qd2) * qd2 - 0.5 * (d11 * qd1 * qd1 + 2.0 * d12 * qd1 * qd2 + d22 * qd2 * qd2);
g2 = -p(10) * s + p(11) * c;
f1 = p(12) * qd1 + p(14) * tanh_safe(qd1 / vc1) + p(16);
f2 = p(13) * qd2 + p(15) * tanh_safe(qd2 / vc2);
tau1 = u_N + p(17) * tanh_safe(u_N / u_eps) - cor1 - f1;
tau2 = -cor2 - g2 - f2;
a1 = (m22 * tau1 - m12 * tau2) / detM;
a2 = (-m12 * tau1 + m11 * tau2) / detM;

% ---- auxiliary filter and robust feedback (README section 5)
qt1 = y1 - q1;  qt2 = y2 - q2;
eta1 = pf1 - (alpha + k_r) * qt1;  eta2 = pf2 - (alpha + k_r) * qt2;
e1 = qt1 + nu1;  e2 = qt2 + nu2;
chi1 = -(3.0 * alpha + k_r) * eta1 + (2.0 - alpha * alpha) * qt1 - nu1;
chi2 = -(3.0 * alpha + k_r) * eta2 + (2.0 - alpha * alpha) * qt2 - nu2;
dqd1 = a1 + k_s * sign(e1) + chi1;
dqd2 = a2 + k_s * sign(e2) + chi2;
dpf1 = -(k_r + 2.0 * alpha) * pf1 - nu1 + ((alpha + k_r) ^ 2 + 1.0) * qt1;
dpf2 = -(k_r + 2.0 * alpha) * pf2 - nu2 + ((alpha + k_r) ^ 2 + 1.0) * qt2;
dnu1 = pf1 - alpha * nu1 - (alpha + k_r) * qt1;
dnu2 = pf2 - alpha * nu2 - (alpha + k_r) * qt2;

% ---- forward Euler, accepted only if the new state is finite
n_q1 = q1 + dt * qd1;   n_q2 = q2 + dt * qd2;
n_qd1 = qd1 + dt * dqd1;  n_qd2 = qd2 + dt * dqd2;
n_pf1 = pf1 + dt * dpf1;  n_pf2 = pf2 + dt * dpf2;
n_nu1 = nu1 + dt * dnu1;  n_nu2 = nu2 + dt * dnu2;
if bad(n_q1) || bad(n_q2) || bad(n_qd1) || bad(n_qd2) || bad(n_pf1) || bad(n_pf2) || bad(n_nu1) || bad(n_nu2)
    flag = flag + 4;                 % keep the old state; hold the last good estimate
    est = est_last;
    return;
end
q1 = n_q1;  q2 = n_q2;  qd1 = n_qd1;  qd2 = n_qd2;
pf1 = n_pf1;  pf2 = n_pf2;  nu1 = n_nu1;  nu2 = n_nu2;
est_last = est;


function b = bad(v)
% true for NaN or Inf
b = isnan(v) || isinf(v);


function t = tanh_safe(z)
% tanh(z) from exp(-2|z|) (never overflows); exactly +-1 beyond |z| = 20, as double tanh gives
if z > 20.0
    t = 1.0;
elseif z < -20.0
    t = -1.0;
else
    a = exp(-2.0 * abs(z));
    t = (1.0 - a) / (1.0 + a);
    if z < 0.0
        t = -t;
    end
end
