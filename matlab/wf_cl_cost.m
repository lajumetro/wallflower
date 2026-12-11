function J = wf_cl_cost(model, gains, Ts, umax)
%WF_CL_COST  Tuning cost: ITAE + overshoot penalty + final error + output smoothness, tested on
%   gains x1, x1.4, x0.7 and an extra 1-period delay (robustness).  Step +3 cm at t = 2 s.
dref = 3.0; Tend = 28.0;
n  = floor(Tend / Ts);
sp = 15 * ones(n, 1);
sp(floor(2.0 / Ts) + 1 : end) = 15 + dref;
t  = (0:n-1)' * Ts;
cases = [1.0 0; 1.4 0; 0.7 0; 1.0 1];
J = 0;
for q = 1:size(cases, 1)
    gm = cases(q, 1); dl = cases(q, 2);
    [y, u] = wf_cl_sim(model, gains, sp, Ts, umax, gm, dl);
    if any(~isfinite(y)) || max(abs(y)) > 200
        J = 1e6; return
    end
    e    = sp - y;
    itae = sum(t .* abs(e)) * Ts / 100;
    os   = max(0, (max(y) - sp(end)) / dref);
    tail = mean(abs(e(end - floor(4.0 / Ts) + 1 : end)));
    chat = sum(abs(diff(u))) * 0.2;
    if gm == 1.0 && dl == 0, w = 1.0; else, w = 0.5; end
    J = J + w * (itae + 40 * max(0, os - 0.15)^2 + 8 * tail + 0.15 * chat);
end
end
