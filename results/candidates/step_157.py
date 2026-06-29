import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -----------------------------------------------------------------
    # 1. Extract inputs
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -----------------------------------------------------------------
    # 2. Coil sensitivity support mask
    # -----------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        mask = support.expand(-1, 2, -1, -1).contiguous()   # (1,2,320,320)

    # -----------------------------------------------------------------
    # 3. Helper functions
    # -----------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    def A_adj_A(x: torch.Tensor) -> torch.Tensor:
        """Compute A^H A x using the provided gradient method."""
        # gradient(·, zero_obs) = 2 * A^H A x   (since obs=0)
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(rhs: torch.Tensor,
                 x0: torch.Tensor,
                 rho: float,
                 mask: torch.Tensor,
                 max_iter: int = 12,
                 tol: float = 1e-6) -> torch.Tensor:
        """
        Solve (A^H A + ρ I) x = rhs with CG, enforcing support via mask.
        rhs and x0 are already masked.
        """
        x = x0.clone().contiguous()
        r = rhs - (A_adj_A(x) + rho * x)
        r = r * mask
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = A_adj_A(p) + rho * p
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
            if rs_new < tol:
                break
            beta = rs_new / rs_old
            p = r + beta * p
            p = p * mask
            rs_old = rs_new
        return x

    # -----------------------------------------------------------------
    # 4. Hyper‑parameters
    # -----------------------------------------------------------------
    num_outer   = 60                 # outer ADMM iterations
    sigma_start = 10.0               # initial noise level
    sigma_end   = net.sigma_min      # final noise level (~0.02)
    cg_iters    = 12                 # inner CG iterations per step
    final_steps = 25                 # final refinement steps
    final_lr    = 0.005              # step size for final refinement

    # Clipping threshold: 1.5× max absolute value of mvue (generous)
    with torch.no_grad():
        clip_val = 1.5 * mvue.abs().max().item()
    clip_val = max(clip_val, 5.0)    # ensure a minimum range

    # -----------------------------------------------------------------
    # 5. Noise schedule (geometric decay)
    # -----------------------------------------------------------------
    log_sigma = torch.linspace(
        math.log(sigma_start), math.log(sigma_end), num_outer, device=device
    )
    sigma_sched = torch.exp(log_sigma)  # (num_outer,) on device

    # -----------------------------------------------------------------
    # 6. Initialise variables (all inside support)
    # -----------------------------------------------------------------
    x = mvue.clone() * mask          # primal variable
    z = x.clone()                    # auxiliary (denoised) variable
    u = torch.zeros_like(x)          # scaled dual variable

    # -----------------------------------------------------------------
    # 7. Main ADMM loop with continuation
    # -----------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)
        rho_i = 1.0 / (sigma_i * sigma_i)   # natural penalty strength

        # ---------- Data‑consistency subproblem ----------
        # Solve  (A^H A + ρ I) x = A^H y + ρ (z - u)
        v = z - u
        rhs = mvue + rho_i * v
        with torch.no_grad():
            x = cg_solve(rhs, x, rho_i, mask, max_iter=cg_iters)

        # ---------- Denoising (proximal of the prior) ----------
        with torch.no_grad():
            # Input to the denoiser: x + u (as in standard ADMM)
            z_new = net(x + u, sigma_t)
            z = z_new * mask

        # ---------- Dual update ----------
        u = u + (x - z)
        u = u * mask

        # ---------- Safe guarding ----------
        for t in (x, z, u):
            t.data.clamp_(-clip_val, clip_val)
            t.data = t.data * mask
            if torch.isnan(t).any() or torch.isinf(t).any():
                t.data = torch.nan_to_num(t.data, nan=0.0,
                                          posinf=clip_val, neginf=-clip_val)

    # -----------------------------------------------------------------
    # 8. Final data‑consistency refinement (no prior)
    # -----------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clip_val, clip_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -----------------------------------------------------------------
    # 9. Return result
    # -----------------------------------------------------------------
    return {"recon": x}