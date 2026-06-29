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
    # Coil support mask (region where coil sensitivities are effectively non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support   = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # Expand to (1, 2, 320, 320) – same mask for real and imaginary parts
        support_mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Helper: Conjugate‑Gradient solver for (AᴴA + ρI) x = b
    # -------------------------------------------------------------------------
    def cg_solve(A_adj_A_callable, b, x0, rho, max_iter=10, tol=1e-5):
        """
        Solve (AᴴA + ρI) x = b with initial guess x0.
        A_adj_A_callable(x) returns AᴴA x.
        """
        x = x0.clone().contiguous()
        r = b - (A_adj_A_callable(x) + rho * x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for it in range(max_iter):
            Ap = A_adj_A_callable(p) + rho * p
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
    # Precompute constant part of the normal equations
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)
    def A_adj_A(x):
        # gradient of (1/2)||A x||² = AᴴA x, extracted from forward_op.gradient
        return 0.5 * forward_op.gradient(x, zero_obs)

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    N_outer    = 50                      # outer ADMM iterations
    sigma_start = 10.0                   # initial denoising noise level
    sigma_end   = net.sigma_min          # final denoising noise level
    rho         = 0.5                    # ADMM penalty parameter (fixed)
    cg_iters    = 5                      # CG iterations per outer step
    final_steps = 20                     # final data‑consistency gradient steps
    final_lr    = 5e-3                   # step size for final refinement
    clip_val    = 10.0                   # value range for stability

    # -------------------------------------------------------------------------
    # Noise schedule (geometric)
    # -------------------------------------------------------------------------
    log_sigma = torch.linspace(
        math.log(sigma_start), math.log(sigma_end), N_outer, device=device
    )
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Initialise primal, auxiliary and dual variables
    # -------------------------------------------------------------------------
    x = mvue.clone() * support_mask      # primal variable
    z = x.clone()                        # auxiliary (denoised) variable
    u = torch.zeros_like(x)              # scaled dual variable

    # Pre‑compute Aᴴy (the zero‑filled adjoint) as the constant part of the RHS
    mvue_const = mvue.clone()

    # -------------------------------------------------------------------------
    # Main ADMM loop with decreasing noise schedule
    # -------------------------------------------------------------------------
    for i in range(N_outer):
        sigma_i = sigma_sched[i].item()
        sigma_tensor = torch.as_tensor(sigma_i, device=device)

        # --- 1. Data‑consistency subproblem ---
        # Solve (AᴴA + ρI) x = Aᴴy + ρ (z - u)
        v = z - u
        rhs = mvue_const + rho * v
        def lin_op(x_in):
            return A_adj_A(x_in) + rho * x_in
        with torch.no_grad():
            x = cg_solve(lin_op, rhs, x, rho=0.0,  # rho already included in lin_op
                         max_iter=cg_iters)
        x = x.clamp(-clip_val, clip_val) * support_mask

        # --- 2. Denoising (proximal step of the learned prior) ---
        with torch.no_grad():
            z = net(x + u, sigma_tensor)
        z = z.clamp(-clip_val, clip_val) * support_mask

        # --- 3. Dual update ---
        u = u + (x - z)
        u = u.clamp(-clip_val, clip_val) * support_mask

        # Safety against NaN / Inf (should rarely happen)
        for t in (x, z, u):
            if torch.isnan(t).any() or torch.isinf(t).any():
                t.data = torch.nan_to_num(t.data, nan=0.0,
                                          posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (least‑squares only, no prior)
    # -------------------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x.clamp(-clip_val, clip_val) * support_mask
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Return final reconstruction
    # -------------------------------------------------------------------------
    return {"recon": x * support_mask}