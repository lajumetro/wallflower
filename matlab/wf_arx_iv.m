function [a, b, c, resid, n0] = wf_arx_iv(y, u, na, nb, nk, r, nlag)
%WF_ARX_IV  ARX(na,nb,nk) with offset:
%     y(k) = -a1 y(k-1) ... -a_na y(k-na) + b1 u(k-nk) ... + b_nb u(k-nk-nb+1) + c
%   r = []   -> ordinary least squares
%   r = excitation signal (setpoint) -> IV method, instruments r(k-1..k-nlag): suitable for noisy closed-loop data.
if nargin < 7, nlag = 12; end
y = y(:); u = u(:);
useIV = ~isempty(r);
n0 = max([na, nb + nk - 1, nlag * useIV]);
N  = numel(y);
ks = (n0 + 1 : N)';
X  = zeros(numel(ks), na + nb + 1);
for i = 1:na
    X(:, i) = -y(ks - i);
end
for j = 0:nb-1
    X(:, na + j + 1) = u(ks - nk - j);
end
X(:, end) = 1;
Y = y(ks);
if ~useIV
    th = X \ Y;
else
    r = r(:);
    Z = zeros(numel(ks), nlag + 1);
    for i = 1:nlag
        Z(:, i) = r(ks - i);
    end
    Z(:, end) = 1;
    th = wf_iv(X, Y, Z);
end
resid = Y - X * th;
a = th(1:na)';
b = th(na+1 : na+nb)';
c = th(na + nb + 1);
end
