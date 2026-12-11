# wallflower MATLAB / Simulink

This folder is the MATLAB side of `wf_core.py` and `wallfollower_sim_rev12.py`. Keep it as the `matlab/` subfolder next to those files. The scripts read and write `..\matlab_exchange\`.

## How to use

1. **File mode (easiest):** in the Python app, open **Setpoint / Identification / MATLAB panel**, then click **Export data**.
   In MATLAB, `cd` to the `matlab` folder and run `wf_main`. Results are written to `matlab_exchange/wf_result.json`.
   In Python, click **Load wf_result.json**, then **Apply PID from MATLAB & test step**.
2. **MATLAB Engine:** run `pip install matlabengine` with the matching MATLAB version, then use **Send & run in MATLAB**. This calls `wf_matlab_pipeline.m` directly.
3. **Standalone (no Python):** run `wf_main` without an export file. The data is generated from the Simulink models `wf_physical` and `wf_motor_experiment`.
4. **MATLAB to Python:** `out = wf_py_call('tune')`, `wf_py_call('zn')`, or `wf_py_call('step','dref',5)`. This requires `pyenv`.

## Simulink

`wf_build_simulink` builds two models automatically, without manual drawing:

- `wf_physical.slx`: full robot chain: setpoint, EMA 0.5, PID (anti-windup ±0.3, Kd on the measurement), clamp, L298N dead-zone duty, first-order motor, differential kinematics, heading, wall distance, and sensor model (noise, 60 ms ZOH, 0-40 cm limit, sensor ahead of the axle).
- `wf_lateral_id.slx`: the same loop with the identified ARX model (`wf_result.mat`) as the plant. Compare it with `wf_physical`.

`wf_workspace` sets the model variables: Kp, Ki, Kd, base, wall, bias, tau, ARX model, and PRBS or step setpoint.
Example: `ex = wf_sim_data('wf_physical', 60, struct('kp',0.08,'sp_kind','step','amp',3))`.

## Files

| File | Purpose |
|---|---|
| `wf_main.m` | Full workflow, plots, and `wf_result.json` |
| `wf_matlab_pipeline.m` | Entry point from Python (matlab.engine) |
| `wf_id_motor.m` | Static gain a, b and first-order ARX-IV tau; compares with `tfest` when a toolbox is available |
| `wf_id_lateral.m`, `wf_arx_iv.m`, `wf_iv.m` | ARX(na,nb,nk) with IV on closed-loop data; selects the order by closed-loop validation |
| `wf_cl_sim.m`, `wf_cl_cost.m`, `wf_tune_pid.m` | Closed-loop simulation that matches the firmware, ITAE plus overshoot and robustness cost, and tuning |
| `wf_build_simulink.m`, `wf_workspace.m`, `wf_sim_data.m` | Simulink models and experiment runner |
| `wf_defaults.m`, `wf_duty.m`, `wf_motor_experiment.m`, `wf_toolboxes.m`, `wf_py_call.m`, `wf_fitpct.m` | Support files |

Toolboxes: the basic workflow needs MATLAB only, plus Simulink for the models. System Identification and Control System Toolbox are optional.

Note: the Simulink physical model simplifies the angled sensors into a perpendicular distance at the sensor point. Identification results from Python data and from `wf_physical` can differ slightly.
