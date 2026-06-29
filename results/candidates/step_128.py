import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -------------------------------------------------------------------------
    # Extract inputs
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # Coil support mask (region where sensitivity maps are non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        maps = forward_op.maps                     # (1, C, 320, 320) complex
        support = (maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    num_outer = 30                 # number of outer RED iterations
    lr = 0.04                      # step size for gradient descent
    momentum = 0.9                 # momentum coefficient
    alpha_reg = 1.0                # weight of RED regularizer (x - D(x))
    sigma_start = 10.0             # initial denoising noise level
    sigma_end = net.sigma_min      # final denoising level (≈ 0.02)
    final_steps = 20               # final data‑only gradient steps
    final_lr = 0.005               # step size for final refinement
    max_val_factor = 1.5           # clipping bound based on mvue range

    # -------------------------------------------------------------------------
    # Noise schedule (geometric)
    # -------------------------------------------------------------------------
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** (
        torch.linspace(0.0, 1.0, num_outer, device=device)
    )

    # -------------------------------------------------------------------------
    # Initialise variables inside support
    # -------------------------------------------------------------------------
    x = mvue.clone() * mask
    v = torch.zeros_like(x)        # momentum buffer

    # -------------------------------------------------------------------------
    # RED iterations with decreasing sigma
    # -------------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)

        # Data consistency gradient
        grad_data = forward_op.gradient(x, observation)   # shape (1,2,320,320)

        # Denoising step (prior)
        with torch.no_grad():
            z = net(x, sigma_t)   # D(x, sigma)

        # RED regularizer gradient: (x - D(x))
        reg_grad = x - z

        # Total gradient
        grad_total = grad_data + alpha_reg * reg_grad

        # Gradient descent with momentum
        v = momentum * v - lr * grad_total
        x = x + v

        # Enforce support and clip to plausible range
        x = x * mask
        max_val = mvue.abs().max().item() * max_val_factor
        x = x.clamp(-max_val, max_val)

        # Safety: remove NaN / Inf if any
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=max_val, neginf=-max_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (without prior)
    # -------------------------------------------------------------------------
    for _ in range(final_steps):
        grad_data = forward_op.gradient(x, observation)
        x = x - final_lr * grad_data
        x = x * mask
        max_val = mvue.abs().max().item() * max_val_factor
        x = x.clamp(-max_val, max_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=max_val, neginf=-max_val)

    # -------------------------------------------------------------------------
    # Return final reconstruction
    # -------------------------------------------------------------------------
    return {"recon": x}