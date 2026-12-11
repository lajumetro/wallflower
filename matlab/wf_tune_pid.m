function tn = wf_tune_pid(model, Ts, g0, umax)
%WF_TUNE_PID  Find Kp, Ki, Kd that minimize wf_cl_cost on the identified model (fminsearch on log-gains).
%   g0 = initial gains [Kp Ki Kd].  Tried from several starting points; the one with the smallest cost is chosen.
lo = log(1e-5); hi = log(4.0);
f  = @(x) wf_cl_cost(model, exp(min(max(x, lo), hi)), Ts, umax);
starts = {log(max(g0(:)', 1e-3)), log([0.05 0.01 0.01]), log(max(g0(:)', 1e-3)) + 0.5};
% additional starting points from pidtune (Control System Toolbox), if available
try
    if license('test', 'Control_Toolbox') && exist('pidtune', 'file')
        G  = tf(model.b, [1 model.a], Ts, 'Variable', 'z^-1', 'InputDelay', model.nk);
        C  = pidtune(G, 'PID');
        gg = [C.Kp, C.Ki * Ts, C.Kd / Ts];
        if all(isfinite(gg)) && all(gg > 0), starts{end+1} = log(gg); end %#ok<AGROW>
    end
catch
end
opt = optimset('MaxIter', 500, 'MaxFunEvals', 2000, 'TolX', 1e-4, 'TolFun', 1e-6, 'Display', 'off');
bestx = []; bestf = inf;
for q = 1:numel(starts)
    [x, fx] = fminsearch(f, starts{q}, opt);
    if fx < bestf, bestf = fx; bestx = x; end
end
g = exp(min(max(bestx, lo), hi));
n = floor(28.0 / Ts); sp = 15 * ones(n, 1); sp(floor(2.0 / Ts) + 1 : end) = 18;
[y, u] = wf_cl_sim(model, g, sp, Ts, umax);
e  = y(floor(2.0 / Ts) + 1 : end) - 18;
os = max(0, (max(y) - 18) / 3 * 100);
bd = find(abs(e) > 0.15);
if isempty(bd), ts = 0; else, ts = bd(end) * Ts; end
tn.kp = g(1); tn.ki = g(2); tn.kd = g(3); tn.cost = bestf;
tn.os_pred = os; tn.ts_pred = ts;
tn.t = (0:n-1)' * Ts; tn.y = y; tn.u = u; tn.sp = sp;
end
