function res = wf_id_lateral(t, sp, uc, y, Ts, gains, umax, orders)
%WF_ID_LATERAL  Identify lateral dynamics (PID output uc -> sensor distance to wall [cm]) from
%   CLOSED-LOOP data.  Excitation = PRBS setpoint; estimator = ARX + IV method (instrument = setpoint).
%   Order is chosen automatically from candidate ARX(na,nb,nk): data split 65 % estimation / 35 % validation, then the order
%   with the best closed-loop simulation fit on the validation data is selected; the final model is re-estimated on all data.
if nargin < 8 || isempty(orders), orders = [2 2 1; 3 2 1; 2 3 1; 3 3 1]; end
t = t(:); sp = sp(:); uc = uc(:); y = y(:);
m  = t > 2.0;
y_ = y(m); u_ = uc(m); s_ = sp(m);
N  = numel(y_); ne = floor(0.65 * N);
best = []; tried = zeros(size(orders, 1), 4);
for q = 1:size(orders, 1)
    na = orders(q, 1); nb = orders(q, 2); nk = orders(q, 3);
    [a, b, c] = wf_arx_iv(y_(1:ne), u_(1:ne), na, nb, nk, s_(1:ne));
    mdl = struct('a', a, 'b', b, 'c', c, 'nk', nk, 'Ts', Ts);
    spv = s_(ne+1:end); yv = y_(ne+1:end);
    ys  = wf_cl_sim(mdl, gains, spv, Ts, umax);
    fcl = wf_fitpct(yv, ys);
    tried(q, :) = [na nb nk fcl];
    if isempty(best) || fcl > best.fit
        best = struct('fit', fcl, 'order', [na nb nk]);
    end
end
na = best.order(1); nb = best.order(2); nk = best.order(3);
[a, b, c, resid, n0] = wf_arx_iv(y_, u_, na, nb, nk, s_);
model = struct('a', a, 'b', b, 'c', c, 'nk', nk, 'Ts', Ts, 'na', na, 'nb', nb);
fit1  = wf_fitpct(y_(n0+1:end), y_(n0+1:end) - resid);
zp    = roots([1, a]);
ps    = log(zp) / Ts;                                   % poles in the s-plane [rad/s]
tau_est = NaN;
rs = real(ps(abs(imag(ps)) < 1e-6 & real(ps) < -0.5));
if ~isempty(rs), tau_est = -1 / max(rs); end
res.ok = true; res.model = model; res.Ts = Ts;
res.order = best.order; res.fit_cl = best.fit; res.fit_1step = fit1;
res.tried = tried; res.poles_z = zp(:); res.poles_s = ps(:); res.tau_est = tau_est;
end
