function D = wf_defaults()
%WF_DEFAULTS  Robot default parameters (same as default_params() in wf_core.py).
%   D = wf_defaults()  ->  struct of physical parameters, power profile, PID gains, and fallback ARX model.
D.R_WHEEL = 0.0325;          % wheel radius [m]
D.TRACK   = 0.1613;          % distance between wheels [m] (CAD). Report uses 0.183
D.K6      = 20.9;            % rad/s per duty at 6 V
D.Ts      = 0.06;            % firmware control period [s]
D.DT      = 0.01;            % physics step of the Python simulator [s]

D.power = struct('name', {'A: 7.4 V (LM2596 -> L298N)', 'B: 4S direct (14.8 V)', 'C: 3S direct (11.1 V)'}, ...
                 'vmot', {5.4, 12.8, 9.1}, ...
                 'max_duty', {0.90, 0.38, 0.59}, ...
                 'dead', {0.25, 0.10, 0.15});
D.active = 1;                % index of the power profile in use

D.kp = 0.06;  D.ki = 0.02;  D.kd = 0.0125;
D.base  = 0.1187049567616369;   % base command -> v0 = 0.20 m/s on profile A
D.sp    = 15;                   % wall distance setpoint [cm]
D.noise = 0.1;                  % sensor noise standard deviation [cm]
D.bias  = 2.0;                  % left motor imbalance [%]
D.wall  = -1;                   % +1 = left wall, -1 = right wall
D.tau_m = 0.15;                 % "true" motor time constant in the simulator [s]
D.umax  = 0.6;                  % PID output limit
D.v0    = 0.20;                 % cruise speed [m/s]

% Fallback lateral ARX model (Python identification result, ARX(2,3,1), Ts = 0.06 s)
% y(k) = -a1 y(k-1) - a2 y(k-2) + b1 u(k-1) + b2 u(k-2) + b3 u(k-3) + c
D.arx.a  = [-1.9087338791262218  0.9006496774370156];
D.arx.b  = [ 2.0009254491292956  0.7910986705302617  -1.0111733706399881];
D.arx.c  = -0.10082524745907771;
D.arx.nk = 1;
D.arx.Ts = 0.06;
end
