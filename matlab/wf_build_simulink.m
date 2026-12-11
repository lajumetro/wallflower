function wf_build_simulink(do_open)
%WF_BUILD_SIMULINK  Programmatically build two Simulink models (no manual drawing needed):
%
%   wf_physical.slx     PHYSICAL robot model, closed loop, basis for the identification experiment:
%                       setpoint -> EMA 0.5 -> PID (Kp, Ki + anti-windup +-0.3, Kd on measurement) -> clamp +-umax
%                       -> left/right mix -> dead-zone duty (L298N) -> order-1 motor (tau) -> differential kinematics
%                       -> heading theta -> distance to wall d  (d' = -wall * v * sin(theta))
%                       -> sensor ahead of the wheel axle (d + x_s sin theta, + noise, ZOH Ts, limit 0..40 cm) -> back to EMA.
%   wf_lateral_id.slx   The SAME closed loop, but the plant is replaced by the identified ARX model (wf_main.m).
%                       Used to compare the identified model against the physical model, and to tune the PID.
%
%   Variables are read from the base workspace via wf_workspace (automatically called by the model InitFcn).
if nargin < 1, do_open = true; end
here = fileparts(mfilename('fullpath'));
addpath(here);
wf_workspace;
build_physical(here);
build_lateral(here);
if do_open
    open_system(fullfile(here, 'wf_physical.slx'));
    open_system(fullfile(here, 'wf_lateral_id.slx'));
end
disp('Models built: wf_physical.slx, wf_lateral_id.slx  (Run, then open Scope).');
end

% =====================================================================================================
function build_physical(here)
mdl = 'wf_physical';
newmodel(mdl);
% ------------------------------------------------------------- setpoint & controller
add(mdl, 'SP', 'simulink/Sources/From Workspace', [30 60 110 90], ...
    'VariableName', 'wf_sp_ts', 'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value', 'SampleTime', 'wf_Ts');
controller(mdl, 190, 40);
% ------------------------------------------------------------- actuator
add(mdl, 'WallSign', 'simulink/Math Operations/Gain', [620 60 670 90], 'Gain', 'wf_wall');
add(mdl, 'Half',    'simulink/Math Operations/Gain', [700 30 750 60], 'Gain', '0.5');
add(mdl, 'NegHalf', 'simulink/Math Operations/Gain', [700 110 750 140], 'Gain', '-0.5');
add(mdl, 'Base',    'simulink/Sources/Constant',     [700 70 750 100], 'Value', 'wf_base');
add(mdl, 'SumL', 'simulink/Math Operations/Sum', [790 30 815 60], 'Inputs', '++', 'IconShape', 'rectangular');
add(mdl, 'SumR', 'simulink/Math Operations/Sum', [790 110 815 140], 'Inputs', '++', 'IconShape', 'rectangular');
add(mdl, 'SatL', 'simulink/Discontinuities/Saturation', [850 30 890 60], 'UpperLimit', '1', 'LowerLimit', '-1');
add(mdl, 'SatR', 'simulink/Discontinuities/Saturation', [850 110 890 140], 'UpperLimit', '1', 'LowerLimit', '-1');
expr = '(abs(u(1))>=0.02)*sign(u(1))*(wf_dead+(wf_maxd-wf_dead)*abs(u(1)))';
add(mdl, 'DutyL', 'simulink/User-Defined Functions/Fcn', [930 30 1000 60], 'Expr', expr);
add(mdl, 'DutyR', 'simulink/User-Defined Functions/Fcn', [930 110 1000 140], 'Expr', expr);
add(mdl, 'GainL', 'simulink/Math Operations/Gain', [1040 30 1100 60], 'Gain', 'wf_kmotL');
add(mdl, 'GainR', 'simulink/Math Operations/Gain', [1040 110 1100 140], 'Gain', 'wf_kmot');
add(mdl, 'MotL', 'simulink/Continuous/Transfer Fcn', [1140 25 1220 65], 'Numerator', '[1]', 'Denominator', '[wf_tau 1]');
add(mdl, 'MotR', 'simulink/Continuous/Transfer Fcn', [1140 105 1220 145], 'Numerator', '[1]', 'Denominator', '[wf_tau 1]');
% differential kinematics
add(mdl, 'SumV', 'simulink/Math Operations/Sum', [1270 40 1295 70], 'Inputs', '++', 'IconShape', 'rectangular');
add(mdl, 'Gv',   'simulink/Math Operations/Gain', [1320 40 1380 70], 'Gain', 'wf_R/2');
add(mdl, 'SumW', 'simulink/Math Operations/Sum', [1270 110 1295 140], 'Inputs', '-+', 'IconShape', 'rectangular');
add(mdl, 'Gw',   'simulink/Math Operations/Gain', [1320 110 1380 140], 'Gain', 'wf_R/wf_L');
add(mdl, 'Theta', 'simulink/Continuous/Integrator', [1420 110 1450 140], 'InitialCondition', '0');
add(mdl, 'SinT',  'simulink/Math Operations/Trigonometric Function', [1480 110 1520 140], 'Operator', 'sin');
add(mdl, 'Vsin',  'simulink/Math Operations/Product', [1560 60 1590 100]);
add(mdl, 'GD',    'simulink/Math Operations/Gain', [1620 65 1700 95], 'Gain', '-100*wf_wall');
add(mdl, 'Dist',  'simulink/Continuous/Integrator', [1740 65 1770 95], 'InitialCondition', 'wf_sp0');
% sensor
add(mdl, 'Noise', 'simulink/Sources/Band-Limited White Noise', [1740 150 1800 180], ...
    'Cov', 'wf_noise_cov', 'Ts', 'wf_Ts', 'seed', '[23341]');
add(mdl, 'SensG', 'simulink/Math Operations/Gain', [1560 150 1640 180], 'Gain', '-100*wf_wall*wf_sx');   % sensor ahead of the wheel axle
add(mdl, 'SumN', 'simulink/Math Operations/Sum', [1830 65 1855 105], 'Inputs', '+++', 'IconShape', 'rectangular');
add(mdl, 'ZOH',  'simulink/Discrete/Zero-Order Hold', [1890 65 1930 95], 'SampleTime', 'wf_Ts');
add(mdl, 'SatD', 'simulink/Discontinuities/Saturation', [1970 65 2010 95], 'UpperLimit', '40', 'LowerLimit', '0');
% log
logs(mdl, 'd_log', 'Dist', 1, [1800 210 1880 240]);
logs(mdl, 'y_log', 'SatD', 1, [2060 65 2140 95]);
logs(mdl, 'uc_log', 'SatU', 1, [620 200 700 230]);
logs(mdl, 'sp_log', 'SP', 1, [190 200 270 230]);
add(mdl, 'Scope', 'simulink/Sinks/Scope', [2060 130 2100 170]);
try, set_param([mdl '/Scope'], 'NumInputPorts', '3'); catch, end

% ------------------------------------------------------------- signal path
ln(mdl, 'SatU/1', 'WallSign/1');
ln(mdl, 'WallSign/1', 'Half/1');
ln(mdl, 'WallSign/1', 'NegHalf/1');
ln(mdl, 'Half/1', 'SumL/1');   ln(mdl, 'Base/1', 'SumL/2');
ln(mdl, 'NegHalf/1', 'SumR/2'); ln(mdl, 'Base/1', 'SumR/1');
ln(mdl, 'SumL/1', 'SatL/1');   ln(mdl, 'SumR/1', 'SatR/1');
ln(mdl, 'SatL/1', 'DutyL/1');  ln(mdl, 'SatR/1', 'DutyR/1');
ln(mdl, 'DutyL/1', 'GainL/1'); ln(mdl, 'DutyR/1', 'GainR/1');
ln(mdl, 'GainL/1', 'MotL/1');  ln(mdl, 'GainR/1', 'MotR/1');
ln(mdl, 'MotL/1', 'SumV/1');   ln(mdl, 'MotR/1', 'SumV/2');
ln(mdl, 'MotL/1', 'SumW/1');   ln(mdl, 'MotR/1', 'SumW/2');      % w = (wr - wl): '-+'
ln(mdl, 'SumV/1', 'Gv/1');     ln(mdl, 'SumW/1', 'Gw/1');
ln(mdl, 'Gw/1', 'Theta/1');    ln(mdl, 'Theta/1', 'SinT/1');
ln(mdl, 'Gv/1', 'Vsin/1');     ln(mdl, 'SinT/1', 'Vsin/2');
ln(mdl, 'Vsin/1', 'GD/1');     ln(mdl, 'GD/1', 'Dist/1');
ln(mdl, 'Dist/1', 'SumN/1');   ln(mdl, 'Noise/1', 'SumN/2');
ln(mdl, 'SinT/1', 'SensG/1');  ln(mdl, 'SensG/1', 'SumN/3');       % d_sensor = d + x_s sin(theta)
ln(mdl, 'SumN/1', 'ZOH/1');    ln(mdl, 'ZOH/1', 'SatD/1');
ln(mdl, 'SatD/1', 'Meas/1');                                   % -> EMA inside the controller
ln(mdl, 'Dist/1', 'd_log/1');  ln(mdl, 'SatD/1', 'y_log/1');
ln(mdl, 'SatU/1', 'uc_log/1'); ln(mdl, 'SP/1', 'sp_log/1');
ln(mdl, 'SP/1', 'Scope/1');    ln(mdl, 'Dist/1', 'Scope/2');   ln(mdl, 'SatU/1', 'Scope/3');
finish(mdl, here, 'ode4', '0.01', 60);
end

% =====================================================================================================
function build_lateral(here)
mdl = 'wf_lateral_id';
newmodel(mdl);
add(mdl, 'SP', 'simulink/Sources/From Workspace', [30 60 110 90], ...
    'VariableName', 'wf_sp_ts', 'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value', 'SampleTime', 'wf_Ts');
controller(mdl, 190, 40);
add(mdl, 'Ueq',  'simulink/Math Operations/Sum', [620 60 645 90], 'Inputs', '+-', 'IconShape', 'rectangular');
add(mdl, 'UeqC', 'simulink/Sources/Constant', [560 110 610 140], 'Value', 'wf_ueq');
add(mdl, 'ARX',  'simulink/Discrete/Discrete Filter', [690 55 800 95], ...
    'Numerator', 'wf_Bn', 'Denominator', 'wf_Ad', 'SampleTime', 'wf_Ts');
add(mdl, 'Yop',  'simulink/Sources/Constant', [770 130 820 160], 'Value', 'wf_sp0');
add(mdl, 'SumY', 'simulink/Math Operations/Sum', [850 60 875 90], 'Inputs', '++', 'IconShape', 'rectangular');
add(mdl, 'Noise', 'simulink/Sources/Band-Limited White Noise', [850 150 910 180], ...
    'Cov', 'wf_noise_cov', 'Ts', 'wf_Ts', 'seed', '[23341]');
add(mdl, 'SumN', 'simulink/Math Operations/Sum', [940 60 965 90], 'Inputs', '++', 'IconShape', 'rectangular');
add(mdl, 'SatD', 'simulink/Discontinuities/Saturation', [1000 60 1040 90], 'UpperLimit', '40', 'LowerLimit', '0');
logs(mdl, 'y_log', 'SatD', 1, [1090 60 1170 90]);
logs(mdl, 'uc_log', 'SatU', 1, [620 200 700 230]);
logs(mdl, 'sp_log', 'SP', 1, [190 200 270 230]);
logs(mdl, 'd_log', 'SumY', 1, [900 210 980 240]);
add(mdl, 'Scope', 'simulink/Sinks/Scope', [1090 120 1130 160]);
try, set_param([mdl '/Scope'], 'NumInputPorts', '3'); catch, end

ln(mdl, 'SatU/1', 'Ueq/1');  ln(mdl, 'UeqC/1', 'Ueq/2');
ln(mdl, 'Ueq/1', 'ARX/1');
ln(mdl, 'ARX/1', 'SumY/1');  ln(mdl, 'Yop/1', 'SumY/2');
ln(mdl, 'SumY/1', 'SumN/1'); ln(mdl, 'Noise/1', 'SumN/2');
ln(mdl, 'SumN/1', 'SatD/1');
ln(mdl, 'SatD/1', 'Meas/1');
ln(mdl, 'SumY/1', 'd_log/1'); ln(mdl, 'SatD/1', 'y_log/1');
ln(mdl, 'SatU/1', 'uc_log/1'); ln(mdl, 'SP/1', 'sp_log/1');
ln(mdl, 'SP/1', 'Scope/1'); ln(mdl, 'SumY/1', 'Scope/2'); ln(mdl, 'SatU/1', 'Scope/3');
finish(mdl, here, 'FixedStepDiscrete', 'wf_Ts', 60);
end

% =====================================================================================================
% Controller firmware: EMA 0.5 -> PID -> clamp.  Input block 'Meas' (measured distance), output 'SatU' (uc).
function controller(mdl, x, y)
add(mdl, 'Meas', 'simulink/Math Operations/Gain', [x y+160 x+40 y+190], 'Gain', '1');          % feedback entry point
% EMA:  dF(k) = 0.5 dF(k-1) + 0.5 d(k)
add(mdl, 'EMA_g1', 'simulink/Math Operations/Gain', [x+80 y+160 x+120 y+190], 'Gain', '0.5');
add(mdl, 'EMA_sum', 'simulink/Math Operations/Sum', [x+160 y+160 x+185 y+190], 'Inputs', '++', 'IconShape', 'rectangular');
add(mdl, 'EMA_z', 'simulink/Discrete/Unit Delay', [x+160 y+230 x+200 y+260], 'InitialCondition', 'wf_sp0', 'SampleTime', 'wf_Ts');
add(mdl, 'EMA_g2', 'simulink/Math Operations/Gain', [x+80 y+230 x+120 y+260], 'Gain', '0.5');
set_param([mdl '/EMA_z'], 'Orientation', 'left'); set_param([mdl '/EMA_g2'], 'Orientation', 'left');
% PID
add(mdl, 'Err', 'simulink/Math Operations/Sum', [x y x+25 y+30], 'Inputs', '+-', 'IconShape', 'rectangular');
add(mdl, 'Kp', 'simulink/Math Operations/Gain', [x+60 y-30 x+110 y], 'Gain', 'wf_kp');
add(mdl, 'Ki', 'simulink/Math Operations/Gain', [x+60 y+30 x+110 y+60], 'Gain', 'wf_ki');
add(mdl, 'Integ', 'simulink/Discrete/Discrete-Time Integrator', [x+140 y+25 x+190 y+65], ...
    'IntegratorMethod', 'Integration: Backward Euler', 'SampleTime', 'wf_Ts', ...
    'LimitOutput', 'on', 'UpperSaturationLimit', '0.3', 'LowerSaturationLimit', '-0.3');
add(mdl, 'Deriv', 'simulink/Discrete/Discrete Derivative', [x+260 y+100 x+310 y+130], ...
    'SampleTime', 'wf_Ts', 'ICPrevious', 'wf_sp0');
add(mdl, 'Kd', 'simulink/Math Operations/Gain', [x+340 y+100 x+390 y+130], 'Gain', '-wf_kd');
add(mdl, 'SumPID', 'simulink/Math Operations/Sum', [x+420 y x+445 y+60], 'Inputs', '+++', 'IconShape', 'rectangular');
add(mdl, 'SatU', 'simulink/Discontinuities/Saturation', [x+470 y+15 x+510 y+45], 'UpperLimit', 'wf_umax', 'LowerLimit', '-wf_umax');
ln(mdl, 'Meas/1', 'EMA_g1/1');
ln(mdl, 'EMA_g1/1', 'EMA_sum/1');
ln(mdl, 'EMA_sum/1', 'EMA_z/1');
ln(mdl, 'EMA_z/1', 'EMA_g2/1');
ln(mdl, 'EMA_g2/1', 'EMA_sum/2');
ln(mdl, 'SP/1', 'Err/1');
ln(mdl, 'EMA_sum/1', 'Err/2');
ln(mdl, 'Err/1', 'Kp/1');  ln(mdl, 'Err/1', 'Ki/1');
ln(mdl, 'Ki/1', 'Integ/1');
ln(mdl, 'EMA_sum/1', 'Deriv/1'); ln(mdl, 'Deriv/1', 'Kd/1');
ln(mdl, 'Kp/1', 'SumPID/1'); ln(mdl, 'Integ/1', 'SumPID/2'); ln(mdl, 'Kd/1', 'SumPID/3');
ln(mdl, 'SumPID/1', 'SatU/1');
end

% =====================================================================================================
function newmodel(mdl)
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
open_system(mdl);
end

function add(mdl, name, lib, pos, varargin)
add_block(lib, [mdl '/' name], 'Position', pos, varargin{:});
end

function ln(mdl, a, b)
add_line(mdl, a, b, 'autorouting', 'on');
end

function logs(mdl, var, src, port, pos)   %#ok<INUSD>
add(mdl, var, 'simulink/Sinks/To Workspace', pos, 'VariableName', var, 'SaveFormat', 'Array', ...
    'SampleTime', 'wf_Ts');
end

function finish(mdl, here, solver, step, T)
set_param(mdl, 'InitFcn', 'if ~exist(''wf_Ts'', ''var''), wf_workspace; end');
set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', solver, 'FixedStep', step, 'StopTime', num2str(T));
set_param(mdl, 'SaveTime', 'on', 'ReturnWorkspaceOutputs', 'on');
save_system(mdl, fullfile(here, [mdl '.slx']));
end
