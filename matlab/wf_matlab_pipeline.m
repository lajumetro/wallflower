function res = wf_matlab_pipeline(t, sp, uc, y, Ts, params_json, mt, mu, mw, mh, mts)
%WF_MATLAB_PIPELINE  Called from Python (matlab.engine) by the "Send & run in MATLAB" button:
%   motor identification  ->  lateral identification (ARX + IV)  ->  PID tuning from the model.
%   Output = struct (jsonencoded by Python):  res.motor, res.lateral, res.pid, res.toolboxes
D = wf_defaults();
p = struct();
if nargin >= 6 && ~isempty(params_json)
    p = jsondecode(params_json);
    if isfield(p, 'params'), p = p.params; end
end
gains = [wf_get(p, 'kp', D.kp), wf_get(p, 'ki', D.ki), wf_get(p, 'kd', D.kd)];
umax  = wf_get(p, 'umax', D.umax);
if isfield(p, 'power') && ischar(p.power)
    k = find(strncmp({D.power.name}, p.power, 1), 1);
    if ~isempty(k), D.active = k; end
end
pw = D.power(D.active);
res = struct();
res.toolboxes = wf_toolboxes();

% ---- motor
if nargin >= 11 && ~isempty(mt)
    m = wf_id_motor(mt, mu, mw, mh, mts, pw);
    res.motor = struct('K', m.K, 'tau', m.tau, 'a', m.a, 'b', m.b, 'fit', m.fit, 'tau_tfest', m.tau_tfest);
end

% ---- lateral + tuning
L = wf_id_lateral(t, sp, uc, y, Ts, gains, umax);
res.lateral = struct('fit_cl', L.fit_cl, 'fit_1step', L.fit_1step, 'order', L.order, ...
                     'tau_est', L.tau_est, 'a', L.model.a, 'b', L.model.b, 'c', L.model.c, 'nk', L.model.nk);
tn = wf_tune_pid(L.model, Ts, gains, umax);
res.pid = struct('method', 'ITAE + overshoot + robustness (fminsearch on the ARX model)', ...
                 'Kp', tn.kp, 'Ki', tn.ki, 'Kd', tn.kd, 'os', tn.os_pred, 'ts', tn.ts_pred);
end

function v = wf_get(s, name, def)
if isfield(s, name) && ~isempty(s.(name)), v = double(s.(name)); else, v = def; end
end
