function s = wf_toolboxes()
%WF_TOOLBOXES  Summary of available toolboxes (the basic flow needs no toolbox at all).
s = 'base MATLAB';
if license('test', 'Identification_Toolbox'), s = [s ' + System Identification']; end
if license('test', 'Control_Toolbox'),        s = [s ' + Control System']; end
if license('test', 'Simulink'),               s = [s ' + Simulink']; end
end
