% Does the released Htanh.m clip a vector? Run in MATLAB (or Octave).
% Point the path at trajectory_length_analysis/ in a checkout of raminmh/liquid_time_constant_networks.
addpath('PATH/TO/trajectory_length_analysis');
disp(Htanh([0.5; 2; -3])')   % a true hard tanh prints 0.5 1 -1; the identity prints 0.5 2 -3

% Output in MATLAB Online, 12 Nov 2026:
%     0.5000    2.0000   -3.0000
