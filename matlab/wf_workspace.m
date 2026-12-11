function wf_workspace(opts)
%WF_WORKSPACE  Fill the base workspace with the variables used by the Simulink models (wf_physical, wf_lateral_id).
%   wf_workspace                      -> default parameters + identified ARX model (wf_result.mat) if present
%   wf_workspace(struct('kp',0.08))   -> override some parameters / setpoint settings
%   Setpoint settings (opts):  sp_kind = 'prbs' | 'step' | 'const',  amp [cm],  bit [s],  t0 [s],  Tmax [s],  seed
%   The Simulink model calls this script via the InitFcn callback, so the variables are always available.
if nargin < 1, opts = struct(); end
D = wf_defaults();
f = fieldnames(opts);
for i = 1:numel(f)
    if isfield(D, f{i}), D.(f{i}) = opts.(f{i}); end
end
opt = @(n, d) wf_opt(opts, n, d);
here = fileparts(mfilename('fullpath'));

% ---- identified ARX model (saved by wf_main); fall back if absent
arx = D.arx;
rf = fullfile(here, 'wf_result.mat');
if exist(rf, 'file') && opt('use_result', true)
    S = load(rf);
    if isfield(S, 'lat_model'), arx = S.lat_model; end
end
nk = arx.nk;  a = arx.a(:)';  b = arx.b(:)';
ssum = sum(b);
if abs(ssum) > 1e-12, u_eq = -arx.c / ssum; else, u_eq = 0; end

pw = D.power(D.active);
v = struct();
v.wf_Ts = D.Ts;           v.wf_kp = D.kp;     v.wf_ki = D.ki;    v.wf_kd = D.kd;
v.wf_umax = D.umax;       v.wf_base = D.base; v.wf_wall = D.wall;
v.wf_bias = D.bias;       v.wf_tau = D.tau_m; v.wf_R = D.R_WHEEL;  v.wf_L = D.TRACK;
v.wf_sx = 0.1042;         % side sensor position ahead of the wheel axle [m]
v.wf_sp0 = D.sp;          v.wf_noise = D.noise;
v.wf_dead = pw.dead;      v.wf_maxd = pw.max_duty;
v.wf_kmot  = D.K6 * pw.vmot / 6;                 % rad/s per duty
v.wf_kmotL = v.wf_kmot * (1 - D.bias / 100);     % left motor weaker by 'bias'
v.wf_noise_cov = (D.noise * 0.86)^2 * D.Ts;      % band-limited noise power (std ~ noise*sin(59.4 deg))
v.wf_ueq = max(-D.umax, min(D.umax, u_eq));
v.wf_Bn  = [zeros(1, nk), b];                    % ARX numerator (in z^-1), already includes the nk delay
v.wf_Ad  = [1, a];                               % ARX denominator
v.wf_arx_c = arx.c;

% ---- setpoint [t, sp] (zero-order hold)
kind = opt('sp_kind', 'prbs'); amp = opt('amp', 3.0); bit = opt('bit', 4.0); t0 = opt('t0', 3.0);
Tmax = opt('Tmax', 120.0); seed = opt('seed', 5);
tt = (0:D.Ts:Tmax)';
sp = D.sp * ones(size(tt));
switch kind
    case 'prbs'
        rng(seed);
        nb = ceil((Tmax - t0) / bit) + 1;
        s  = sign(randn(nb, 1)); s(s == 0) = 1;
        on = tt >= t0;
        sp(on) = D.sp + amp * s(floor((tt(on) - t0) / bit) + 1);
    case 'step'
        sp(tt >= t0) = D.sp + amp;
end
v.wf_sp_ts = [tt, sp];

n = fieldnames(v);
for i = 1:numel(n), assignin('base', n{i}, v.(n{i})); end
end

function x = wf_opt(s, n, d)
if isfield(s, n), x = s.(n); else, x = d; end
end
