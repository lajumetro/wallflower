function ex = wf_sim_data(model, T, opts)
%WF_SIM_DATA  Run a Simulink model and return the experiment data (same format as wf_lateral.csv):
%   ex.t, ex.sp, ex.uc, ex.y  (y = raw distance read by the sensor [cm]),  ex.d (true distance).
%   model = 'wf_physical' (robot physics, nonlinear)  or  'wf_lateral_id' (plant = identified ARX model)
%   opts  : struct for wf_workspace (e.g. struct('kp',0.08,'sp_kind','step'))
if nargin < 2, T = 90; end
if nargin < 3, opts = struct(); end
opts.Tmax = max(T + 5, 10);
wf_workspace(opts);
if ~bdIsLoaded(model), load_system(model); end
out = sim(model, 'StopTime', num2str(T));
Ts = evalin('base', 'wf_Ts');
sp = squeeze(out.get('sp_log')); uc = squeeze(out.get('uc_log')); y = squeeze(out.get('y_log'));
n  = min([numel(sp), numel(uc), numel(y)]);
ex.t = (0:n-1)' * Ts; ex.sp = sp(1:n); ex.uc = uc(1:n); ex.y = y(1:n); ex.Ts = Ts;
try
    d = squeeze(out.get('d_log')); ex.d = d(1:min(n, numel(d)));
catch
    ex.d = [];
end
end
