import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -------------------------------------------------------------------------
    # Extract inputs
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # Coil support mask (where coil sensitivities are non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        mask = support.expand(-1, 2, -1, -1).contiguous()   # (1, 2, 320, 320)

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    sigma_start   = 80.0                # initial noise level
    sigma_end     = net.sigma_min       # ≈ 0.02
    num_levels    = 25                  # number of annealing levels
    steps_per_lvl = 4                   # gradient steps per level
    lr_base       = 0.03                # base learning rate (scaled by sigma)
    final_steps   = 20                  # final data‑consistency gradient steps
    final_lr      = 0.005               # step size for final refinement
    clip_val      = 15.0                # value clipping

    # -------------------------------------------------------------------------
    # Noise schedule (geometric)
    # -------------------------------------------------------------------------
    log_sigma = torch.linspace(math.log(sigma_start), math.log(sigma_end), num_levels, device=device)
    sigma_vals = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Initialisation (inside support)
    # -------------------------------------------------------------------------
    x = mvue.clone().contiguous() * mask

    # -------------------------------------------------------------------------
    # Annealed score‑based reconstruction
    # -------------------------------------------------------------------------
    for sigma_i in sigma_vals:
        sigma_t = torch.as_tensor(sigma_i, device=device)
        # learning rate scaled so that updates stay small
        lr = lr_base * (sigma_t.item() / sigma_start)

        for _ in range(steps_per_lvl):
            # ----- score of the prior (approximate) -----
            with torch.no_grad():
                denoised = net(x, sigma_t)               # D(x, sigma)
            score_prior = (x - denoised) / (sigma_t ** 2)   # ∇ log p(x)

            # ----- data‑consistency gradient -----
            data_grad = forward_op.gradient(x, observation)   # ∇ ||Ax – y||²

            # ----- combined gradient descent (negative log‑posterior) -----
            x = x - lr * (data_grad + score_prior)

            # ----- support enforcement and clipping -----
            x = x * mask
            x = x.clamp(-clip_val, clip_val)

            # safety against NaN / Inf
            if torch.isnan(x).any() or torch.isinf(x).any():
                x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (no prior)
    # -------------------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clip_val, clip_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Return reconstruction
    # -------------------------------------------------------------------------
    return {"recon": x}