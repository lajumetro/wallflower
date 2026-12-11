function d = wf_duty(u, pw)
%WF_DUTY  Command u (-1..1) -> PWM duty, exactly the duty() function in firmware (dead-zone + MAX_DUTY).
u = max(-1, min(1, u));
if abs(u) < 0.02
    d = 0;
else
    d = sign(u) * (pw.dead + (pw.max_duty - pw.dead) * abs(u));
end
end
