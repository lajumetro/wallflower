function ex = wf_motor_experiment(D, seed, h, tach_noise)
%WF_MOTOR_EXPERIMENT  Motor identification experiment on the SIMULATOR MODEL (in MATLAB, no Python):
%   static phase : duty steps 0.1..1.0 then down 0.9..0.1 (1.4 s per level)
%   dynamic phase: two-level PRBS 0.35 / 0.85, bit width 0.6 s
%   Output w = wheel angular velocity [rad/s] + tachometer noise.
if nargin < 2, seed = 11; end
if nargin < 3, h = 0.02; end
if nargin < 4, tach_noise = 0.4; end
pw  = D.power(D.active);
kk  = D.K6 * pw.vmot / 6;
levels = [0.1:0.1:1.0, 0.9:-0.2:0.1];
dur = 1.4 * ones(size(levels));
t_static = sum(dur);
rng(seed);
bits = 0.35 + 0.5 * (rand(1, 48) > 0.5);
levels = [levels, bits]; dur = [dur, 0.6 * ones(1, 48)];
uu = []; ph = [];
for i = 1:numel(levels)
    n = round(dur(i) / h);
    uu = [uu; levels(i) * ones(n, 1)];                               %#ok<AGROW>
    ph = [ph; double(sum(dur(1:i-1)) >= t_static - 1e-9) * ones(n, 1)]; %#ok<AGROW>
end
tt = (0:numel(uu)-1)' * h;
w = 0; ws = zeros(size(uu));
sub = round(h / D.DT);
for k = 1:numel(uu)
    ws(k) = w;                                       % output sampled BEFORE u(k) takes effect
    ss = kk * wf_duty(uu(k), pw);
    for s = 1:sub
        w = w + (ss - w) * (D.DT / D.tau_m);
    end
end
wm = ws + tach_noise * randn(size(ws));
ex = struct('t', tt, 'u', uu, 'w', wm, 'w_true', ws, 'phase', ph, 'h', h, 't_static', t_static);
end
