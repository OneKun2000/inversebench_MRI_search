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
    # Coil support mask (region where sensitivity maps are nonzero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support_mask = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # expand to (1, 2, 320, 320) – same for real and imaginary parts
        mask = support_mask.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    n_iter       = 100                # number of DPS iterations
    sigma_max    = 50.0               # initial noise level
    sigma_min    = net.sigma_min      # ~0.02
    lr           = 0.15               # step size for gradient descent
    momentum     = 0.85               # momentum coefficient
    # Final CG refinement
    cg_iters     = 20
    final_beta   = 1e-4               # small Tikhonov regularisation

    # -------------------------------------------------------------------------
    # Noise schedule (logarithmic)
    # -------------------------------------------------------------------------
    log_sigma = torch.linspace(math.log(sigma_max), math.log(sigma_min), n_iter, device=device)
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Helper: Preconditioned Conjugate Gradient for (A^H A + beta I) x = b
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    def A_adj_A(x):
        # forward_op.gradient(x, zero_obs) = 2 * A^H A x
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(b, x0, beta, max_iter=20, tol=1e-6):
        x = x0.clone().contiguous().mul_(mask)    # enforce support
        r = b - (A_adj_A(x) + beta * x)
        r = r * mask
        p = r.clone()
        rs_old = (r * r).sum()
        for _ in range(max_iter):
            Ap = A_adj_A(p) + beta * p
            Ap = Ap * mask
            pAp = (p * Ap).sum()
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            x = x * mask
            r = r - alpha * Ap
            r = r * mask
            rs_new = (r * r).sum()
            if rs_new < tol:
                break
            beta_cg = rs_new / rs_old
            p = r + beta_cg * p
            p = p * mask
            rs_old = rs_new
        return x

    # -------------------------------------------------------------------------
    # Initialise with zero‑filled adjoint, projected onto support
    # -------------------------------------------------------------------------
    x = mvue.clone() * mask

    # Momentum buffer
    v = torch.zeros_like(x)

    # Clipping threshold to avoid extreme values
    clip_val = max(5.0, mvue.abs().max().item() * 1.5)

    # -------------------------------------------------------------------------
    # Main loop: diffusion posterior sampling
    # -------------------------------------------------------------------------
    for i in range(n_iter):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)

        # --- Score from denoiser ---
        with torch.no_grad():
            denoised = net(x, sigma_t)                # D(x, sigma)
        score = (denoised - x) / (sigma_i * sigma_i)

        # --- Data consistency gradient ---
        # forward_op.gradient returns 2 * A^H(A x - y) → divide by 2
        grad_data = 0.5 * forward_op.gradient(x, observation)

        # --- Total gradient and update ---
        grad_total = grad_data + score
        v = momentum * v - lr * grad_total          # with momentum
        x = x - v                                     # x += -v  (since v = -lr*grad)
        x = x * mask
        # Safety clipping
        x = x.clamp(-clip_val, clip_val)
        # Replace NaN / Inf if any
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (CG)
    # -------------------------------------------------------------------------
    # Solve (A^H A + beta I) x = A^H y  with a tiny beta for stability
    rhs = mvue          # A^H y
    x = cg_solve(rhs, x, final_beta, max_iter=cg_iters)
    x = x * mask

    # -------------------------------------------------------------------------
    # Return reconstruction
    # -------------------------------------------------------------------------
    return {"recon": x}