function [oy, ou] = wf_cl_sim(model, gains, sp, Ts, umax, gm, xd)
%WF_CL_SIM  CLOSED-LOOP simulation of the identified ARX model + firmware-exact controller
%   (EMA 0.5 -> PID with anti-windup +-0.3 -> clamp +-umax).   sp = setpoint each control period [cm].
%   gm = plant gain multiplier (robustness test), xd = extra delay [periods].
if nargin < 6, gm = 1.0; end
if nargin < 7, xd = 0; end
a = model.a(:)'; b = model.b(:)'; c = model.c; nk = model.nk + xd;
na = numel(a); nb = numel(b);
kp = gains(1); ki = gains(2); kd = gains(3);
sp = sp(:); N = numel(sp);
ssum = sum(b);
if abs(ssum) > 1e-12, u_eq = -c / ssum; else, u_eq = 0; end
u_eq = max(-umax, min(umax, u_eq));
y  = sp(1) * ones(N + 5, 1);
uh = u_eq  * ones(N + 5, 1);
dF = sp(1); dprev = dF; it = 0;
oy = zeros(N, 1); ou = zeros(N, 1);
c_eff = -(sum(b) * u_eq);              % keep the initial operating point stationary
for k = 1:N
    d   = min(max(y(k), 0), 40);
    dF  = 0.5 * dF + 0.5 * d;
    err = sp(k) - dF;
    it  = max(-0.3, min(0.3, it + ki * err * Ts));
    u   = kp * err + it - kd * (dF - dprev) / Ts;
    u   = max(-umax, min(umax, u));
    dprev = dF;
    uh(k) = u; oy(k) = y(k); ou(k) = u;
    v = c_eff;
    for i = 1:na
        idx = k - i + 1;
        if idx >= 1, v = v - a(i) * y(idx); else, v = v - a(i) * y(1); end
    end
    for j = 0:nb-1
        idx = k - nk - j;              % 0-based Python index (k_py + 1 - nk - j)
        if idx >= 0, un = uh(idx + 1); else, un = u_eq; end
        v = v + gm * b(j + 1) * un;
    end
    y(k + 1) = v;
    if abs(v) > 1e4
        oy(k+1:end) = 1e4;
        break
    end
end
end
