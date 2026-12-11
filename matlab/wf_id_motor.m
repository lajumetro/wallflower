function res = wf_id_motor(t, u, w, h, t_static, pw)
%WF_ID_MOTOR  Identify DC motor (command u -> wheel angular velocity w).
%   (A) static : w = a*u + b   (a = gain, b = offset due to dead-zone), from the last 0.5 s of each step
%   (B) dynamic: order-1 ARX  w(k+1) = alpha w(k) + beta u(k) + gamma  with IV method  ->  tau = -h/ln(alpha)
%   Final model:  Omega(s)/U(s) = a / (tau s + 1)
%   pw = active power profile (vmot, max_duty, dead) to convert a into K [rad/s per V].
t = t(:); u = u(:); w = w(:);
% ---- (A) static
ns = round(1.4 / h);  nhalf = floor(0.5 / h);
nlev = round(t_static / 1.4);
su = zeros(nlev, 1); sw = zeros(nlev, 1); i0 = 0;
for q = 1:nlev
    idx = (i0 + ns - nhalf + 1) : (i0 + ns);
    su(q) = mean(u(idx)); sw(q) = mean(w(idx));
    i0 = i0 + ns;
end
ab = [su, ones(nlev, 1)] \ sw;
a_gain = ab(1); b_off = ab(2);
% ---- (B) dynamic (data after the static phase)
m  = t >= t_static - 1e-9;
wk = w(m); uk = u(m);
Y  = wk(2:end);
X  = [wk(1:end-1), uk(1:end-1), ones(numel(wk) - 1, 1)];
nl = 8;
Z  = ones(numel(wk) - 1, nl + 1);
for i = 0:nl-1
    Z(:, i + 1) = circshift(uk(1:end-1), i);
end
th = wf_iv(X(nl+1:end, :), Y(nl+1:end), Z(nl+1:end, :));
al = th(1); be = th(2); ga = th(3);
if al > 0 && al < 1, tau = -h / log(al); else, tau = NaN; end
Kdyn = be / (1 - al);
wh = zeros(size(uk)); wh(1) = wk(1);
for i = 1:numel(uk) - 1
    wh(i + 1) = al * wh(i) + be * uk(i) + ga;
end
res.a = a_gain; res.b = b_off; res.tau = tau; res.K_dyn = Kdyn;
res.alpha = al; res.beta = be; res.gamma = ga; res.h = h;
res.fit = wf_fitpct(wk, wh);
res.K = a_gain / ((pw.max_duty - pw.dead) * pw.vmot);    % rad/s per V
res.static_u = su; res.static_w = sw;
res.t_dyn = t(m); res.w_dyn = wk; res.w_model = wh;
% ---- (optional) System Identification Toolbox comparison: order-1 tfest on the dynamic data
res.tau_tfest = NaN;
if license('test', 'Identification_Toolbox') && exist('tfest', 'file')
    try
        dat = iddata(wk - mean(wk), uk - mean(uk), h);
        G = tfest(dat, 1, 0);
        p = pole(G); res.tau_tfest = -1 / real(p(1));
    catch
    end
end
end
