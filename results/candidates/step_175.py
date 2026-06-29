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
    # Coil sensitivity support mask (region where coil maps are non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        # magnitude squared sum over coils, threshold
        mask_support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # expand to two channels (real / imaginary)
        mask = mask_support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Helper: zero observation needed for A^H A products
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    def A_adj_A(x: torch.Tensor) -> torch.Tensor:
        """Compute A^H A x using the gradient of ||A(x)||^2."""
        # gradient of ||A(x)||^2 is 2 A^H A x, so we divide by 2
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(x0: torch.Tensor,
                 b: torch.Tensor,
                 beta: float,
                 max_iter: int = 20,
                 tol: float = 1e-5) -> torch.Tensor:
        """
        Solve (A^H A + beta I) x = b with a conjugate gradient method.
        The solution is constrained to the support mask.
        x0 : initial guess
        b  : right-hand side (already masked)
        beta: scalar regularisation (0 = pure least squares)
        """
        x = x0.clone() * mask
        # residual r = b - (A^H A + beta I) x
        r = b - (A_adj_A(x) + beta * x)
        r = r * mask
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())

        for _ in range(max_iter):
            Ap = A_adj_A(p) + beta * p
            Ap = Ap * mask
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            x = x * mask
            r = r - alpha * Ap
            r = r * mask
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol * rs_old:
                break
            beta_cg = rs_new / rs_old
            p = r + beta_cg * p
            p = p * mask
            rs_old = rs_new

        return x

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    num_outer   = 30
    sigma_start = 10.0          # starting noise level (strong prior)
    sigma_end   = net.sigma_min # 0.02
    clip_val    = mvue.abs().max().item() * 2.0  # safe clipping range

    # -------------------------------------------------------------------------
    # Exponential sigma schedule (log‑space)
    # -------------------------------------------------------------------------
    sigma_sched = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_outer,
        device=device
    )

    # -------------------------------------------------------------------------
    # Half‑Quadratic Splitting (HQS) with variable regularisation
    # -------------------------------------------------------------------------
    x = mvue.clone() * mask          # primal variable
    z = x.clone()                    # auxiliary (denoised) variable
    u = torch.zeros_like(x)          # scaled Lagrange multiplier

    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)
        beta = 1.0 / (sigma_i * sigma_i)   # weight for the quadratic penalty

        # ----- Data‑consistency step (CG) -----
        rhs = mvue + beta * (z - u)
        rhs = rhs * mask
        x = cg_solve(x, rhs, beta, max_iter=20, tol=1e-5)

        # ----- Denoising step (proximal operation of the prior) -----
        with torch.no_grad():
            z = net(x + u, sigma_t) * mask

        # ----- Dual update -----
        u = u + (x - z)
        u = u * mask

        # Safety clipping
        x = x.clamp(-clip_val, clip_val)
        z = z.clamp(-clip_val, clip_val)
        u = u.clamp(-clip_val, clip_val)

        # In case of NaN / Inf (should not happen)
        for t in (x, z, u):
            if torch.isnan(t).any() or torch.isinf(t).any():
                t.data = torch.nan_to_num(t.data, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (pure least‑squares, no prior)
    # -------------------------------------------------------------------------
    rhs = mvue * mask
    x_final = cg_solve(x, rhs, 0.0, max_iter=20, tol=1e-6)

    # -------------------------------------------------------------------------
    # Return result
    # -------------------------------------------------------------------------
    return {"recon": x_final * mask}