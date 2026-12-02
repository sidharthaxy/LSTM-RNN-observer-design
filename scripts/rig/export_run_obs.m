function export_run_obs(name, t, X, cols)
%EXPORT_RUN_OBS  Like export_run, plus the live observer's estimates (and optionally the dirty
%   derivatives) as extra columns. R2009a-safe (fopen/fprintf). The first four columns are those of
%   export_run, so experiments/run_rig_evaluation.py and scripts/rig/frozen_observer.py read the file
%   as a normal recording and ignore the extra columns.
%
%   export_run_obs('run8_loop_twotone_obs', simout.time, simout.signals.values, [1 2 3 4 5 6 7])
%   export_run_obs('run8_loop_twotone_obs', simout.time, simout.signals.values, [1 2 3 4 5 6 7 8 9])
%   export_run_obs('run8_loop_twotone_obs', simout.time, simout.signals.values, 1:10)   % + obs_step's flag
%
%   cols(1:3)  cart position [m], pendulum angle [rad], total DAC command [V]   (as export_run)
%   cols(4:7)  observer outputs est(1:4): x_hat, x_dot_hat, angle_hat, angle_dot_hat (logged units)
%   cols(8:9)  optional: dirty-derivative cart and angle velocities s/(0.02 s + 1)
%   cols(10)   optional: obs_step's flag output (0 normal; 1 bad input, 2 bad parameters, 4 held
%              step, 8 the C library's tanh returned NaN; codes add up)

t = t(:);
D = [t, X(:, cols)];
head = 'time_s,cart_pos,pend_angle,command_v,x_hat,x_dot_hat,angle_hat,angle_dot_hat';
if numel(cols) >= 9
    head = [head ',x_dot_dirty,angle_dot_dirty'];
end
if numel(cols) >= 10
    head = [head ',obs_flag'];
end
fmt = ['%.6f' repmat(',%.9g', 1, numel(cols)) '\n'];

fname = [name '.csv'];
fid = fopen(fname, 'w');
if fid < 0
    error('Could not open %s for writing. Check the current folder is writable.', fname);
end
fprintf(fid, '%s\n', head);
fprintf(fid, fmt, D');
fclose(fid);

dt = diff(t);
fprintf('%s: %d rows, %.3f s, median step %.3f ms, largest step %.3f ms\n', ...
        fname, size(D, 1), t(end) - t(1), 1e3 * median(dt), 1e3 * max(dt));
fprintf('  cart [%g, %g], angle [%g, %g], command [%g, %g], angle_dot_hat [%g, %g]\n', ...
        min(D(:, 2)), max(D(:, 2)), min(D(:, 3)), max(D(:, 3)), min(D(:, 4)), max(D(:, 4)), ...
        min(D(:, 8)), max(D(:, 8)));
if max(dt) > 1.5 * median(dt)
    warning('Samples were dropped (gaps in time_s). Repeat the run if the gap is long.');
end
if any(~isfinite(D(:)))
    warning('The file contains NaN or Inf: the observer may have diverged.');
end
if numel(cols) >= 10
    fl = D(:, 11);
    fprintf('  obs_flag: %d nonzero samples (1 input, 2 parameters, 4 held, 8 library tanh NaN), first at row %d\n', ...
            sum(fl ~= 0), find([fl ~= 0; true], 1) - 1);
end
end
