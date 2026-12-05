"""Independent FP64 reference for Flash GDN CP boundary-state validation."""
import torch


def token_forward(q, k, v, log_decay, beta_eff, h, scale):
    """Use token-major normalized Q/K and effective gate/beta for one sequence."""
    q, k, v, log_decay, beta_eff, h = [
        x.to(dtype=torch.float64, device="cpu") for x in (q, k, v, log_decay, beta_eff, h)
    ]
    group = v.shape[1] // k.shape[1]
    q = q.repeat_interleave(group, dim=1)
    k = k.repeat_interleave(group, dim=1)
    outputs = []
    for qt, kt, vt, gt, bt in zip(q, k, v, log_decay, beta_eff):
        h = gt.exp()[:, None, None] * h
        residual = bt[:, None] * (vt - (kt[:, None, :] @ h).squeeze(1))
        h = h + kt[:, :, None] * residual[:, None, :]
        outputs.append(scale * (qt[:, None, :] @ h).squeeze(1))
    return torch.stack(outputs), h


def local_summary(k, v, log_decay, beta_eff):
    """Compute associative (E,M) with an independent per-token recurrence."""
    k, v, log_decay, beta_eff = [
        x.to(dtype=torch.float64, device="cpu") for x in (k, v, log_decay, beta_eff)
    ]
    _, hv, value_dim = v.shape
    key_dim = k.shape[-1]
    e = torch.zeros((hv, key_dim, value_dim), dtype=torch.float64)
    m = torch.eye(key_dim, dtype=torch.float64).expand(hv, -1, -1).clone()
    k = k.repeat_interleave(hv // k.shape[1], dim=1)
    for kt, vt, gt, bt in zip(k, v, log_decay, beta_eff):
        transition = gt.exp()[:, None, None] * (
            torch.eye(key_dim, dtype=torch.float64) - bt[:, None, None] *
            (kt[:, :, None] * kt[:, None, :])
        )
        e = transition @ e + (bt[:, None] * kt)[:, :, None] * vt[:, None, :]
        m = transition @ m
    return e, m
