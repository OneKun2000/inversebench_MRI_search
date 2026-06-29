import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -------------------------------------------------------------------------
    # Extract inputs and device
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # Conjugate Gradient solver for (AᴴA + β I) x = rhs
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)          # used to compute AᴴA(x)

    def cg_solve(rhs: torch.Tensor,
                 beta: float,
                 x0: torch.Tensor,
                 max_iter: int = 15,
                 tol: float = 1e-6) -> torch.Tensor:
        """Solve (AᴴA + β I) x = rhs using CG with warm start x0."""
        x = x0.clone().contiguous()
        r = rhs - (0.5 * forward_op.gradient(x, zero_obs) + beta * x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())

        for _ in range(max_iter):
            # Compute AᴴAp = 0.5 * gradient(p, zero_obs)
            AᴴAp = 0.5 * forward_op.gradient(p, zero_obs)
            Ap = AᴴAp + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            beta_cg = rs_new / rs_old
            p = r + beta_cg * p
            rs_old = rs_new

        return x

    # -------------------------------------------------------------------------
    # Step 1: Initial least‑squares reconstruction (no prior)
    # -------------------------------------------------------------------------
    # Solve AᴴA x = Aᴴ y  using CG from zero
    ls_init = torch.zeros_like(mvue)
    max_iter_ls = 30
    x = cg_solve(mvue, beta=0.0, x0=ls_init, max_iter=max_iter_ls, tol=1e-6)

    # -------------------------------------------------------------------------
    # Hyperparameters for HQS diffusion schedule
    # -------------------------------------------------------------------------
    num_steps = 30                     # number of noise levels
    sigma_min = net.sigma_min          # ≈ 0.02
    sigma_max = net.sigma_max          # ≈ 100

    # Geometric schedule from sigma_max down to sigma_min (exponential decay)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** (
        torch.linspace(1.0, 0.0, num_steps, device=device)
    )
    # Ensure schedule is strictly within [sigma_min, sigma_max]
    sigma_sched = sigma_sched.clamp(min=sigma_min, max=sigma_max)

    # -------------------------------------------------------------------------
    # Step 2: Iterative HQS with denoising prior
    # -------------------------------------------------------------------------
    for i in range(num_steps):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)
        beta = 1.0 / (sigma_i * sigma_i)          # regularisation parameter

        # Denoising step: apply learned prior
        with torch.no_grad():
            z = net(x, sigma_t)

        # Data‑consistency step: solve (AᴴA + β I) x = Aᴴ y + β z
        rhs = mvue + beta * z
        # Use previous x as warm start → faster convergence
        x = cg_solve(rhs, beta, x0=x, max_iter=12, tol=1e-6)

        # Safety clipping (based on statistics of mvue)
        with torch.no_grad():
            max_val = mvue.abs().max().item() * 2.0
            x.clamp_(-max_val, max_val)
            if torch.isnan(x).any() or torch.isinf(x).any():
                x = torch.nan_to_num(x, nan=0.0, posinf=max_val, neginf=-max_val)

    # -------------------------------------------------------------------------
    # Step 3: Final data‑consistency refinement (no prior)
    # -------------------------------------------------------------------------
    # Solve min_x ||A(x) - y||² with CG from current x
    final_cg_iters = 20
    x = cg_solve(mvue, beta=0.0, x0=x, max_iter=final_cg_iters, tol=1e-7)

    # Clamp one more time
    with torch.no_grad():
        max_val = mvue.abs().max().item() * 2.0
        x.clamp_(-max_val, max_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=max_val, neginf=-max_val)

    # -------------------------------------------------------------------------
    # Return result
    # -------------------------------------------------------------------------
    return {"recon": x}