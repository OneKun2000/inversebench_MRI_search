import torch
from math import exp

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract inputs and auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()
    support_2ch = support.expand(-1, 2, -1, -1)

    # ------------------------------------------------------------------
    # 2. Diffusion posterior sampling parameters
    # ------------------------------------------------------------------
    N_steps = 30                     # number of reverse steps
    sigma_max = 10.0                 # initial noise level (must be ≤ net.sigma_max)
    sigma_min = max(net.sigma_min, 0.02)  # final noise level
    # Geometrically spaced sigmas (descending)
    rho = torch.linspace(0.0, 1.0, N_steps, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** rho   # (N_steps,)
    # Schedule for data-consistency step size (decreases over time)
    lr_max = 0.15
    lr_min = 0.005
    lr_sched = lr_max * (lr_min / lr_max) ** rho   # (N_steps,)

    # ------------------------------------------------------------------
    # 3. Initialisation: combine mvue with high‑level noise
    # ------------------------------------------------------------------
    noise = torch.randn_like(mvue)
    x = mvue + sigma_max * noise
    x = x * support_2ch

    # ------------------------------------------------------------------
    # 4. Reverse diffusion with data‑consistency correction
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(N_steps):
            sigma = sigma_sched[i]
            lr = lr_sched[i]

            # ---------- (a) Predict clean image using the denoiser ----------
            x0_pred = net(x, sigma.expand(1).to(device))
            x0_pred = torch.nan_to_num(x0_pred, nan=0.0, posinf=100.0, neginf=-100.0)
            x0_pred = x0_pred * support_2ch

            # ---------- (b) Data‑consistency correction on x0_pred ----------
            grad = forward_op.gradient(x0_pred, observation)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
            x0_corrected = x0_pred - lr * grad
            x0_corrected = torch.nan_to_num(x0_corrected, nan=0.0, posinf=100.0, neginf=-100.0)
            x0_corrected = x0_corrected * support_2ch

            # ---------- (c) Reverse step (deterministic ODE) ----------
            # Score term: (x - x0_pred) / sigma
            score_term = (x - x0_pred) / sigma
            # Schedule handles sigma_next
            if i < N_steps - 1:
                sigma_next = sigma_sched[i+1]
                # Euler step for the probability flow ODE
                x = x + (sigma_next - sigma) * score_term
                # Optionally add stochastic noise (we omit it for speed and stability)
            else:
                sigma_next = 0.0
                # Final step: directly set x to corrected x0
                x = x0_corrected

            # Clamp and apply support
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # ------------------------------------------------------------------
    # 5. Final data‑consistency refinement (gradient descent)
    # ------------------------------------------------------------------
    refine_steps = 15
    refine_lr = 0.1
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - refine_lr * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    return {"recon": x}