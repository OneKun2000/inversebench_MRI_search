import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -----------------------------------------------------------------
    # Extract inputs
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -----------------------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------------------
    num_outer   = 20           # outer ADMM iterations
    rho         = 0.2          # penalty parameter
    inner_steps = 5            # inner gradient steps for data-consistency subproblem
    inner_lr    = 0.05         # step size for inner gradient descent
    sigma_start = 2.0          # starting denoising level
    final_steps = 10           # final data-consistency refinement steps
    final_lr    = 0.01         # step size for final refinement
    clip_val    = 10.0         # value clipping to prevent explosion

    # -----------------------------------------------------------------
    # Noise schedule (exponential decay)
    # -----------------------------------------------------------------
    sigma_end = net.sigma_min
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** (
        torch.linspace(0.0, 1.0, num_outer, device=device)
    )

    # -----------------------------------------------------------------
    # Helper: approximate data-consistency update (inner gradient descent)
    # -----------------------------------------------------------------
    def data_consistency_update(x0: torch.Tensor,
                                v: torch.Tensor,
                                rho: float,
                                steps: int,
                                lr: float) -> torch.Tensor:
        x = x0.clone()
        for _ in range(steps):
            grad = forward_op.gradient(x, observation) + rho * (x - v)
            x = x - lr * grad
            # safety clip
            x = x.clamp(-clip_val, clip_val)
            # replace NaN / Inf if any (should not happen)
            if torch.isnan(x).any() or torch.isinf(x).any():
                x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)
        return x

    # -----------------------------------------------------------------
    # ADMM loop
    # -----------------------------------------------------------------
    x = mvue.clone()           # primal variable (image)
    y = mvue.clone()           # auxiliary variable (denoised)
    u = torch.zeros_like(x)    # scaled dual variable

    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_tensor = torch.as_tensor(sigma_i, device=device).clamp(net.sigma_min, net.sigma_max)

        # 1) Data-consistency subproblem: solve for x
        v = y - u
        x = data_consistency_update(x, v, rho, inner_steps, inner_lr)

        # 2) Denoising (proximal step of the prior)
        with torch.no_grad():
            y = net(x + u, sigma_tensor)

        # 3) Dual update
        u = u + (x - y)

        # Clamp to avoid divergence
        x = x.clamp(-clip_val, clip_val)
        y = y.clamp(-clip_val, clip_val)
        u = u.clamp(-clip_val, clip_val)

        # Additional safety against NaN/inf
        for t in (x, y, u):
            if torch.isnan(t).any() or torch.isinf(t).any():
                t.data = torch.nan_to_num(t.data, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -----------------------------------------------------------------
    # Final data-consistency refinement (no prior)
    # -----------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x.clamp(-clip_val, clip_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -----------------------------------------------------------------
    # Return result
    # -----------------------------------------------------------------
    return {"recon": x}