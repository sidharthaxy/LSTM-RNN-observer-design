% CHECK_OBS_STEP  Offline self-test of obs_step.m. Run in this folder on any MATLAB, including the lab
% PC's R2009a, BEFORE building the Simulink model. Needs, next to this file:
%   frozen_e_params.m
%   reference_run4_twotone_trial3.csv            (python scripts/rig/frozen_observer.py --reference run4_twotone_trial3)
%   reference_run8_loop_twotone_dirty.csv        (... --reference data/rig_2026-11-26/run8_loop_twotone_dirty.csv --rows 2000)
%   run8_loop_twotone_dirty.csv                  (the 26 Nov shadow run, for the live estimates)
% Prints PASS or FAIL for each test.
%
% Note: this runs obs_step in MATLAB's interpreter, with MATLAB's tanh. It cannot reproduce the
% C-library tanh fault of the real-time build (the NaN of 26 Nov 2026); that is checked live through
% the block's flag output (code 8 means the library tanh returned NaN, code 4 a held step).

frozen_e_params;                                     % p_obs (17x1)
all_pass = true;
pf = {'FAIL', 'PASS'};                               % pf{ok + 1}: works on R2009a (no local functions in scripts)

% ---- test 1: the 6 Nov two-tone trial 3, all 50000 samples, against the Python reference
R = csvread('reference_run4_twotone_trial3.csv', 1, 0);
N = size(R, 1);
est = zeros(N, 4);  flags = zeros(N, 1);
clear obs_step
u_prev = 0;
for k = 1:N
    [e, f] = obs_step(R(k, 2), R(k, 3), u_prev, p_obs);
    est(k, :) = e';  flags(k) = f;
    u_prev = R(k, 4);
end
d = max(abs(est - R(:, 5:8)));
ok1 = all(d < 1e-9) && ~any(isnan(est(:))) && all(flags == 0);
fprintf('test 1 (run4 trial 3, %d samples): max |MATLAB - Python| = %.2g %.2g %.2g %.2g, flags %d  -> %s\n', ...
        N, d, max(flags), pf{ok1 + 1});
all_pass = all_pass && ok1;

% ---- test 2: the 26 Nov shadow run, first 2000 samples
R = csvread('reference_run8_loop_twotone_dirty.csv', 1, 0);   % time, x, angle, command, 4 Python estimates
L = csvread('run8_loop_twotone_dirty.csv', 1, 0);             % ... columns 5-8: the live estimates
N = size(R, 1);
est = zeros(N, 4);  flags = zeros(N, 1);
clear obs_step
u_prev = 0;
for k = 1:N
    [e, f] = obs_step(R(k, 2), R(k, 3), u_prev, p_obs);
    est(k, :) = e';  flags(k) = f;
    u_prev = R(k, 4);
end
d_py = max(abs(est - R(:, 5:8)));
live_ok = 1:61;                                               % rows before the live NaN (0-based 0..60)
d_live = max(abs(est(live_ok, :) - L(live_ok, 5:8)));
ok2 = ~any(isnan(est(:))) && ~any(isinf(est(:))) && all(flags == 0) && all(d_py < 1e-9) && all(d_live < 1e-6);
fprintf('test 2 (run8, first %d samples): NaN %d, flags %d, max |MATLAB - Python| = %.2g %.2g %.2g %.2g,\n', ...
        N, sum(isnan(est(:))), max(flags), d_py);
fprintf('        max |MATLAB - live| on rows 0-60 = %.2g %.2g %.2g %.2g  -> %s\n', d_live, pf{ok2 + 1});
all_pass = all_pass && ok2;

% ---- test 3: an invalid input mid-run is held and flagged, and the observer recovers
clear obs_step
u_prev = 0;
est = zeros(200, 4);  flags = zeros(200, 1);
for k = 1:200
    ang = R(k, 3);
    if k == 50
        ang = NaN;                                            % one bad encoder sample
    end
    [e, f] = obs_step(R(k, 2), ang, u_prev, p_obs);
    est(k, :) = e';  flags(k) = f;
    u_prev = R(k, 4);
end
ok3 = flags(50) == 1 && isequal(est(50, :), est(49, :)) && all(flags([1:49, 51:200]) == 0) && ~any(isnan(est(:)));
fprintf('test 3 (NaN angle at sample 50): flag %d, held %d, later NaN %d  -> %s\n', ...
        flags(50), isequal(est(50, :), est(49, :)), sum(isnan(est(:))), pf{ok3 + 1});
all_pass = all_pass && ok3;

if all_pass
    fprintf('ALL PASS\n');
else
    fprintf('FAIL: do not build until this passes\n');
end
