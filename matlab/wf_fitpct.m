function f = wf_fitpct(y, yhat)
%WF_FITPCT  NRMSE fit [%]  (same as fit_percent in Python / 'fit' in compare()).
y = y(:); yhat = yhat(:);
den = norm(y - mean(y));
if den > 1e-12
    f = 100 * (1 - norm(y - yhat) / den);
else
    f = 0;
end
end
