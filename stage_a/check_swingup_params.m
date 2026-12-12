% CHECK_SWINGUP_PARAMS  Offline check of frozen_e_params_swingup.m with obs_step.m. Run it in
% C:\Feedback\Pendulum\Examples\obs on the lab PC (MATLAB R2009a) BEFORE using swingobs. Needs, in
% this folder: obs_step.m (already there), frozen_e_params_swingup.m and check_swingup_params.mat.
%
% check_swingup_params.mat holds 5 s of run17_swingup_trial3 (22.0-27.0 s: the final swing and the
% catch), the command as the observer block sees it (clipped to +-2.5 V) and Python's estimates
% (stage_a/check_export.py, the frozen observer with these parameters, logged units). The script
% replays the stretch through obs_step and prints the largest difference and PASS or FAIL.

frozen_e_params_swingup;                             % p_obs (17x1)
S = load('check_swingup_params.mat');
pf = {'FAIL', 'PASS'};                               % pf{ok + 1}: no local functions in scripts (R2009a)

% the parameters: the file must be the one the expected estimates were made with
dp = max(abs(p_obs(:) - S.p_expected(:)));
ok_p = isequal(size(p_obs), [17 1]) && dp == 0;
fprintf('parameters: %d values, max |p_obs - expected| = %.3g  -> %s\n', numel(p_obs), dp, pf{ok_p + 1});

% the replay: the observer uses the PREVIOUS step's command, as in the Simulink model (Unit Delay)
N = size(S.time_s, 1);
est = zeros(N, 4);  flags = zeros(N, 1);
clear obs_step
u_prev = 0;
for k = 1:N
    [e, f] = obs_step(S.cart_pos(k), S.pend_angle(k), u_prev, p_obs);
    est(k, :) = e';  flags(k) = f;
    u_prev = S.command_v(k);
end
d = max(abs(est - S.est_expected));                  % 1x4: x, x_dot, angle, angle_dot
dmax = max(d);
ok_e = ~any(isnan(est(:))) && ~any(isinf(est(:))) && all(flags == 0) && dmax < S.tol;
fprintf('replay (%d samples, %.3f-%.3f s): max |MATLAB - Python| = %.3g %.3g %.3g %.3g, flags %d\n', ...
        N, S.time_s(1), S.time_s(N), d, max(flags));
fprintf('largest difference %.3g (tolerance %.0g)  -> %s\n', dmax, S.tol, pf{ok_e + 1});

if ok_p && ok_e
    fprintf('PASS\n');
else
    fprintf('FAIL: do not use these parameters in swingobs until this passes\n');
end
