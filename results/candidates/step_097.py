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
    # Coil support mask (region where the coil‑sensitivity is non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support   = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # Expand to (1, 2, 320, 320) – same mask for real and imaginary parts
        support_mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Helper: Conjugate Gradient solver for (A^H A + beta I) x = b
    # -------------------------------------------------------------------------
    def cg_solve(A_adj_A, b, x0, max_iter=10, tol=1e-5):
        """Solve (A^H A + beta I) x = b with initial guess x0."""
        x = x0.clone().contiguous()
        r = b - A_adj_A(x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for it in range(max_iter):
            Ap = A_adj_A(p)
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            beta = rs_new / rs_old
            p = r + beta * p
            rs_old = rs_new
        return x

    # -------------------------------------------------------------------------
    # Precompute constant parts for the linear system
    # -------------------------------------------------------------------------
    # zero observation to compute A^H A x via gradient
    zero_obs = torch.zeros_like(observation)
    def A_adj_A(x):
        # 0.5 * forward_op.gradient(x, zero_obs) = A^H A x
        return 0.5 * forward_op.gradient(x, zero_obs)

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    num_outer     = 35                # HQS outer iterations
    cg_iters      = 10                # CG iterations per outer step
    sigma_start   = 2.0               # initial denoising level
    sigma_end     = 0.05              # final denoising level (slightly above sigma_min)
    final_lr      = 0.005             # step size for final data‑consistency refinement
    final_steps   = 20                # number of final gradient descent steps
    clip_val      = 10.0              # value range

    # -------------------------------------------------------------------------
    # Noise schedule (geometric)
    # -------------------------------------------------------------------------
    log_sigma = torch.linspace(math.log(sigma_start), math.log(sigma_end), num_outer, device=device)
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Initialise variables
    # -------------------------------------------------------------------------
    # Start from the zero‑filled adjoint, masked by support
    x = mvue.clone() * support_mask
    z = x.clone()                     # auxiliary denoised variable

    # -------------------------------------------------------------------------
    # Main HQS loop (alternating data consistency and denoising)
    # -------------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)

        beta_i = 1.0 / (sigma_i * sigma_i)   # weight for the prior term

        # --- Data‑consistency step (CG) ---
        # Solve (A^H A + beta I) x = A^H y + beta * z
        rhs = mvue + beta_i * z
        def A_plus_beta(v):
            return A_adj_A(v) + beta_i * v

        with torch.no_grad():
            x = cg_solve(A_plus_beta, rhs, x0=x, max_iter=cg_iters)
            x = x.clamp(-clip_val, clip_val)
            # Enforce support
            x = x * support_mask

        # --- Denoising step (proximal of the learned prior) ---
        with torch.no_grad():
            z = net(x, sigma_t)
            z = z.clamp(-clip_val, clip_val)
            z = z * support_mask

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (only least‑squares, no prior)
    # -------------------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x.clamp(-clip_val, clip_val)
        x = x * support_mask

        # Safety against NaNs / Infs
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final support mask (optional, already applied)
    # -------------------------------------------------------------------------
    recon = x * support_mask

    return {"recon": recon}