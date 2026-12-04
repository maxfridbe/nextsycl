"""torchdiffeq.odeint, the fixed-grid Euler method AuK uses (method="euler"): y[n+1] = y[n] + (t[n+1] - t[n]) f(t[n], y[n])."""
import torch


def odeint(func, y0, t, method="euler", **_):
    assert method == "euler"
    ys = [y0]
    y = y0
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        y = y + dt.to(y.dtype) * func(t[i], y)
        ys.append(y)
    return torch.stack(ys)
