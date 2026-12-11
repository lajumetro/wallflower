function out = wf_py_call(action, varargin)
%WF_PY_CALL  Call the Python simulation core (wf_core.api_json) from MATLAB.  Requires Python installed (pyenv).
%   out = wf_py_call('defaults')
%   out = wf_py_call('id_lateral', 'T', 90, 'amp', 3, 'bit', 4)
%   out = wf_py_call('tune')           % lateral identification + PID tuning from the model
%   out = wf_py_call('zn')             % automatic Ziegler-Nichols -> Ku, Pu
%   out = wf_py_call('step', 'dref', 5)
%   out = wf_py_call('run', 'T', 60, 'track', 'lurus', 'params', struct('kp', 0.08))
%   action: defaults | run | id_motor | id_lateral | tune | zn | step | report_model
folder = fileparts(fileparts(mfilename('fullpath')));     % folder containing wf_core.py
if count(py.sys.path, folder) == 0
    insert(py.sys.path, int32(0), folder);
end
req = struct('action', action);
for k = 1:2:numel(varargin)
    req.(varargin{k}) = varargin{k+1};
end
out = jsondecode(char(py.wf_core.api_json(jsonencode(req))));
if isfield(out, 'error')
    error('wf_py_call:python', '%s', out.error);
end
end
