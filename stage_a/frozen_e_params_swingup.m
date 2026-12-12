% Frozen Approach-E model parameters, learned by E (rig settings, seed 0, gain_norm="inertia") on
% run17_swingup_trial3 up to its catch (24.706 s), in the rigid-pendulum form: identical to the learned
% model at the hanging position, and right near upright (m12 = ml cos(theta)). Use for hanging and
% balancing alike. Written by stage_a/train_export.py. Order: see scripts/rig/frozen_observer.py.
% Rigid-pendulum values: M+m 2.196 kg, ml 0.1028 kg m, I+ml^2 0.03271 kg m^2, mgl 0.9807 N m,
%   cart viscous 3.205 N s/m, Coulomb 1.028 N, constant force 0.6096 N, drive compensation 0.5774 N
p_obs = [ ...
  +2.195877357805e+00 ; ... % W11_1
  +0.000000000000e+00 ; ... % W11_cos
  +0.000000000000e+00 ; ... % W11_sin
  +0.000000000000e+00 ; ... % W12_1
  +1.028182952155e-01 ; ... % W12_cos
  +0.000000000000e+00 ; ... % W12_sin
  +3.271489672998e-02 ; ... % W22_1
  +0.000000000000e+00 ; ... % W22_cos
  +0.000000000000e+00 ; ... % W22_sin
  +9.806811074727e-01 ; ... % w_cos
  +0.000000000000e+00 ; ... % w_sin
  +3.205101349447e+00 ; ... % dv_x
  +5.158378372901e-04 ; ... % dv_th
  +1.027625116879e+00 ; ... % dc_x
  +0.000000000000e+00 ; ... % dc_th
  +6.096424654922e-01 ; ... % f0
  +5.773817882374e-01 ; ... % k_u
];
