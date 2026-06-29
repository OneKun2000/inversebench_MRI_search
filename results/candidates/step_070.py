import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # ------------------------------------------------------------------
    # Precompute coil support mask (region where coil maps are non-zero)
    # ------------------------------------------------------------------
    with torch.no_grad():
        # maps shape (1, C, 320, 320), complex (maybe stored as complex tensor)
        coil_maps = forward_op.maps  # complex
        # sum of squares over coils
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # expand to (1, 2, 320, 320) – same mask for real and imag
        support_mask = support.expand(-1, 2, -1, -1).contiguous()

    # ------------------------------------------------------------------
    # Helper: conjugate gradient solver for (A^H A + beta I) x = b
    # ------------------------------------------------------------------
    def conjugate_gradient(b: torch.Tensor, beta: float, x0: torch.Tensor,
                           max_iter: int, tol: float = 1e-5) -> torch.Tensor:
        x = x0.clone().contiguous()
        # residual = b - (A^H A + beta I) x
        # compute A^H A x via 0.5 * gradient(x, zero_obs)
        zero_obs = torch.zeros_like(observation)
        def Ax(z):
            return 0.5 * forward_op.gradient(z, zero_obs) + beta * z
        r = b - Ax(x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for it in range(max_iter):
            Ap = Ax(p)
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

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    N_outer      = 30                # number of HQS iterations
    sigma_start  = 3.0               # initial noise level
    sigma_end    = net.sigma_min     # final noise level (≈0.02)
    cg_iters     = 10                # CG iterations per outer step
    init_cg_iters = 15               # CG iterations for initial Tikhonov
    final_cg_iters = 20              # final pure DC refinement
    gamma_init   = 0.01              # Tikhonov regularization weight for init
    clip_val     = 10.0              # value clipping to avoid divergence

    # ------------------------------------------------------------------
    # Step 1: Initial reconstruction via CG (light Tikhonov)
    # Solve (A^H A + gamma_init I) x = A^H y
    # ------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)
    init_rhs = mvue   # A^H y
    with torch.no_grad():
        x = conjugate_gradient(init_rhs, gamma_init, mvue, max_iter=init_cg_iters)
        x = x * support_mask
        x = x.clamp(-clip_val, clip_val)

    # ------------------------------------------------------------------
    # Step 2: Main HQS loop with decreasing sigma
    # ------------------------------------------------------------------
    # Log‑spaced sigma schedule
    log_sigma_start = math.log(sigma_start)
    log_sigma_end   = math.log(sigma_end)
    sigma_sched = torch.exp(torch.linspace(log_sigma_start, log_sigma_end, N_outer, device=device))

    for i in range(N_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)
        beta_i = 1.0 / (sigma_i * sigma_i)   # data‑consistency weight

        # --- Denoising step (prior proximal) ---
        with torch.no_grad():
            v = net(x, sigma_t)
            v = v * support_mask
            v = v.clamp(-clip_val, clip_val)

        # --- Data‑consistency step via CG ---
        rhs = mvue + beta_i * v   # A^H y + beta * v
        with torch.no_grad():
            x = conjugate_gradient(rhs, beta_i, x0=x, max_iter=cg_iters)
            x = x * support_mask
            x = x.clamp(-clip_val, clip_val)

    # ------------------------------------------------------------------
    # Step 3: Final pure data‑consistency refinement (no prior)
    # Solve A^H A x = A^H y using CG
    # ------------------------------------------------------------------
    with torch.no_grad():
        x = conjugate_gradient(mvue, 0.0, x0=x, max_iter=final_cg_iters)
        x = x * support_mask
        x = x.clamp(-clip_val, clip_val)

    # ------------------------------------------------------------------
    # Safety cleanup (NaN / Inf)
    # ------------------------------------------------------------------
    if torch.isnan(x).any() or torch.isinf(x).any():
        x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # ------------------------------------------------------------------
    # Return result
    # ------------------------------------------------------------------
    return {"recon": x}