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
    # Coil support mask (region where sensitivity maps are non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        # magnitude squared threshold → binary mask
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # expand to (1, 2, 320, 320) – same for real and imaginary channels
        mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Helper: conjugate‑gradient solver for (A^H A + beta I) x = b
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)   # used for A^H A via gradient

    def A_adj_A(x):
        """Returns A^H A x (uses the fact that gradient = 2 * A^H A x)."""
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(Afun, b, x0, mask, max_iter=6, tol=1e-6):
        """Solve Afun(x) = b with initial guess x0, enforcing support mask."""
        x = x0.clone().contiguous()
        r = b - Afun(x)
        r = r * mask
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = Afun(p)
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

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    num_outer   = 50                 # number of HQS iterations (sigma steps)
    cg_iters    = 5                  # CG iterations per outer step
    sigma_start = 2.0                # initial denoising level
    sigma_end   = net.sigma_min      # final denoising level (0.02)
    relax_eta   = 0.5                # relaxation for auxiliary variable z
    final_lr    = 0.002              # step size for final data‑consistency refinement
    final_steps = 100                # number of final gradient descent steps
    clip_val    = 5.0                # value clipping threshold

    # -------------------------------------------------------------------------
    # Noise schedule (geometric from sigma_start to sigma_end)
    # -------------------------------------------------------------------------
    log_sigma = torch.linspace(math.log(sigma_start),
                               math.log(sigma_end),
                               num_outer,
                               device=device)
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Initialise variables
    # -------------------------------------------------------------------------
    x = mvue.clone() * mask          # primal variable (current estimate)
    z = x.clone()                    # auxiliary denoised variable

    # -------------------------------------------------------------------------
    # Main HQS loop (alternating data consistency and denoising)
    # -------------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)
        beta_i  = 1.0 / (sigma_i * sigma_i)

        # --- Data‑consistency step (CG) ---
        # Solve (A^H A + beta_i I) x = A^H y + beta_i * z
        rhs = mvue + beta_i * z

        def Afun(v):
            return A_adj_A(v) + beta_i * v

        with torch.no_grad():
            x = cg_solve(Afun, rhs, x0=x, mask=mask, max_iter=cg_iters)
            x = x * mask       # enforce support

        # --- Denoising step (proximal of the learned prior) ---
        with torch.no_grad():
            z_new = net(x, sigma_t)
            # Relaxed update for stability
            z = relax_eta * z_new + (1.0 - relax_eta) * z
            z = z * mask

        # Safety clipping (avoid outliers)
        x = x.clamp(-clip_val, clip_val)
        z = z.clamp(-clip_val, clip_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (no prior, many gradient steps)
    # -------------------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clip_val, clip_val)
        # Safety against NaN / Inf
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final light denoising to remove any residual noise
    # -------------------------------------------------------------------------
    with torch.no_grad():
        sigma_final = torch.as_tensor(net.sigma_min, device=device)
        x = net(x, sigma_final)
        x = x * mask
        x = x.clamp(-clip_val, clip_val)

    # -------------------------------------------------------------------------
    # Return result
    # -------------------------------------------------------------------------
    return {"recon": x}