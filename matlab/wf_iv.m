function th = wf_iv(X, Y, Z)
%WF_IV  Instrumental variable (2SLS).  X = regressors, Y = output, Z = instruments.
%   Removes bias due to measurement noise in the regressors (errors-in-variables) and closed-loop data.
Xh = Z * (Z \ X);
th = Xh \ Y;
end
