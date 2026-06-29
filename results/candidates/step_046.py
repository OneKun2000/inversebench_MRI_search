import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # ---------- Unpack arguments ----------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # ---------- Hyperparameters ----------
    num_outer = 12          # ADMM outer iterations
    inner_gd_steps = 10    # GD steps per data‑consistency subproblem
    rho = 1.0              # penalty parameter
    sigma_high = 8.0       # initial denoising level
    sigma_low = net.sigma_min  # final denoising level
    refine_steps = 20      # final pure data‑consistency GD steps
    refine_lr = 0.1        # step size for refinement

    # ---------- Precompute Lipschitz constant ----------
    # maps: (1, C, 320, 320) complex → magnitude squared, sum over coils
    maps = forward_op.maps
    diag_sq = torch.sum(torch.abs(maps) ** 2, dim=1, keepdim=True)  # (1,1,320,320)
    L = 2.0 * diag_sq.max().item()  # upper bound on largest eigenvalue of 2 A^H A

    # Step size for gradient descent on the augmented Lagrangian subproblem
    eta = 1.0 / (L + rho)

    # ---------- Noise schedule (geometric decay) ----------
    sigma_list = sigma_high * (sigma_low / sigma_high) ** (
        torch.linspace(0.0, 1.0, num_outer, device=device)
    )

    # ---------- ADMM variables ----------
    x = mvue.clone()          # primal estimate
    z = mvue.clone()          # auxiliary variable (denoised)
    u = torch.zeros_like(x)   # scaled dual variable

    # Clamp bounds (safe range)
    clamp_val = 10.0

    # ---------- ADMM loops ----------
    for i in range(num_outer):
        sigma_i = sigma_list[i].item()
        sigma_i_clamped = max(net.sigma_min, min(sigma_i, net.sigma_max))
        sigma_tensor = torch.as_tensor(sigma_i_clamped, device=device)

        # ---- Data‑consistency subproblem ----
        # Minimise: ||A x - y||^2 + rho/2 * ||x - z + u||^2
        # Gradient of this objective w.r.t. x:
        #   grad_data(x) + rho * (x - z + u)
        # where grad_data = forward_op.gradient(x, observation)
        for _ in range(inner_gd_steps):
            grad_data = forward_op.gradient(x, observation)
            grad = grad_data + rho * (x - z + u)
            x = x - eta * grad
            x.clamp_(-clamp_val, clamp_val)

        # ---- Denoising step (proximal of prior) ----
        v = x + u
        with torch.no_grad():
            z = net(v, sigma_tensor)
        z.clamp_(-clamp_val, clamp_val)

        # ---- Dual update ----
        u = u + (x - z)
        u.clamp_(-clamp_val, clamp_val)

    # ---------- Final data‑consistency refinement ----------
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        x = x - refine_lr * grad
        x.clamp_(-clamp_val, clamp_val)

    # ---------- Return result ----------
    return {"recon": x}