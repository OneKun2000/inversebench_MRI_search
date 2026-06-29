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
    # Coil support mask
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        # magnitude squared sum across coils, threshold
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # expand to (1, 2, 320, 320) – same mask for real and imaginary channels
        mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Helper: Projected Conjugate Gradient solver for (A^H A + beta I) x = b
    # -------------------------------------------------------------------------
    def cg_solve(Afun, b, x0, mask, max_iter=15, tol=1e-6):
        """Solve Afun(x) = b with initial guess x0, enforcing x = x * mask."""
        x = x0.clone().contiguous()
        r = b - Afun(x)
        # project residual (optional – helps convergence)
        r = r * mask
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = Afun(p)
            # also project Ap (should be zero outside mask, but ensure)
            Ap = Ap * mask
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            x = x * mask                     # enforce support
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

    # -------------------------------------------------------------------------
    # Precompute A^H A (zero observation)
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)
    def A_adj_A(x):
        # gradient = 2 * A^H (A x); hence 0.5 * gradient = A^H A x
        return 0.5 * forward_op.gradient(x, zero_obs)

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    num_outer     = 40                # HQS outer iterations
    cg_iters      = 15                # CG iterations per outer step
    sigma_start   = 5.0               # initial denoising level
    sigma_end     = 0.03              # final denoising level (just above sigma_min)
    final_lr      = 0.005             # step size for final gradient refinement
    final_steps   = 30                # number of final gradient descent steps

    # -------------------------------------------------------------------------
    # Noise schedule (geometric)
    # -------------------------------------------------------------------------
    log_sigma = torch.linspace(math.log(sigma_start), math.log(sigma_end), num_outer, device=device)
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Initialise variables (inside support)
    # -------------------------------------------------------------------------
    x = mvue.clone() * mask            # primal variable
    z = x.clone()                      # auxiliary denoised variable

    # -------------------------------------------------------------------------
    # Main HQS loop (alternating data consistency and denoising)
    # -------------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)
        beta_i = 1.0 / (sigma_i * sigma_i)

        # --- Data‑consistency step (CG) ---
        # Solve (A^H A + beta I) x = A^H y + beta * z
        rhs = mvue + beta_i * z

        def Afun(v):
            return A_adj_A(v) + beta_i * v

        with torch.no_grad():
            x = cg_solve(Afun, rhs, x0=x, mask=mask, max_iter=cg_iters)
            # x already masked inside cg_solve, but extra safety
            x = x * mask

        # --- Denoising step (proximal of the learned prior) ---
        with torch.no_grad():
            z = net(x, sigma_t)
            # clip to plausible range based on mvue statistics
            z = z * mask

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (only least‑squares, no prior)
    # -------------------------------------------------------------------------
    # Compute a sensible clipping range from mvue
    with torch.no_grad():
        max_val = mvue.abs().max().item() * 1.5   # allow some overshoot
        clip_val = max(5.0, max_val)

    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clip_val, clip_val)
        # safety against NaN / Inf
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final support enforcement
    # -------------------------------------------------------------------------
    recon = x * mask
    return {"recon": recon}