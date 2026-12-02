% Frozen Approach-E model parameters, learned by E (rig settings, seed 0) on run4_twotone_trial2, in the
% rigid-pendulum form: identical to the learned model at the hanging position, and right near upright
% (m12 = ml cos(theta)). Use for hanging and balancing alike.
% Written by scripts/rig/frozen_observer.py --export. Order: see frozen_observer.py.
% Rigid-pendulum values: M+m 2.62 kg, ml 0.1056 kg m, I+ml^2 0.03392 kg m^2, mgl 1.016 N m,
%   cart viscous 2.049 N s/m, Coulomb 1.441 N, constant force 0.5167 N, drive compensation 0.6621 N
p_obs = [ ...
  +2.620316428082e+00 ; ... % W11_1
  +0.000000000000e+00 ; ... % W11_cos
  +0.000000000000e+00 ; ... % W11_sin
  +0.000000000000e+00 ; ... % W12_1
  +1.056469442490e-01 ; ... % W12_cos
  +0.000000000000e+00 ; ... % W12_sin
  +3.391707983287e-02 ; ... % W22_1
  +0.000000000000e+00 ; ... % W22_cos
  +0.000000000000e+00 ; ... % W22_sin
  +1.015502716897e+00 ; ... % w_cos
  +0.000000000000e+00 ; ... % w_sin
  +2.049350914699e+00 ; ... % dv_x
  +4.023328303328e-04 ; ... % dv_th
  +1.441070633128e+00 ; ... % dc_x
  +0.000000000000e+00 ; ... % dc_th
  +5.166831322200e-01 ; ... % f0
  +6.621240160946e-01 ; ... % k_u
];
