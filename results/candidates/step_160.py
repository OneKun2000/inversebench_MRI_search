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
    # Coil sensitivity support mask
    # ------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320)
        # threshold on squared magnitude sum across coils
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        mask = support.expand(-1, 2, -1, -1).contiguous()

    # ------------------------------------------------------------------
    # Helper: conjugate gradient solver for (A^H A + beta I) x = b
    # ------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)            # for A^H A evaluation

    def A_adj_A(x):
        """Return A^H A x using the gradient on a zero observation."""
        # forward_op.gradient(x, zero_obs) = 2 * A^H A x
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(Afun, b, x0, mask, max_iter=20, tol=1e-6):
        """Conjugate gradient with support projection."""
        x = x0.clone().contiguous()
        r = b - Afun(x) * mask                          # project residual
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = Afun(p) * mask
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            x = x * mask                                # enforce support
            r = r - alpha * Ap
            r = r * mask
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            beta = rs_new / rs_old
            p = r + beta * p
            p = p * mask
            rs_old = rs_new
        return x * mask

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    num_outer   = 40                # number of HQS / Nesterov steps
    sigma_start = 20.0              # initial denoising level
    sigma_end   = net.sigma_min     # final level (~0.02)
    momentum    = 0.9               # Nesterov acceleration coefficient
    cg_iters    = 15                # inner CG iterations
    final_steps = 20                # final gradient descent refinement
    final_lr    = 0.002             # step size for final refinement

    # ------------------------------------------------------------------
    # Noise schedule (geometric)
    # ------------------------------------------------------------------
    log_sigma = torch.linspace(math.log(sigma_start), math.log(sigma_end), num_outer, device=device)
    sigma_sched = torch.exp(log_sigma)

    # ------------------------------------------------------------------
    # Initialise variables
    # ------------------------------------------------------------------
    x = mvue.clone() * mask         # current estimate (inside support)
    x_prev = x.clone()              # previous estimate for Nesterov

    # ------------------------------------------------------------------
    # Main loop with Nesterov‑accelerated HQS
    # ------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)

        # --- Nesterov extrapolation ---
        x_hat = x + momentum * (x - x_prev)

        # --- Denoising step (learned prior) ---
        with torch.no_grad():
            z = net(x_hat, sigma_t)         # minimum mean‑square estimate
            z = z * mask

        # --- Data‑consistency step (CG) ---
        beta = 1.0 / (sigma_i * sigma_i)
        rhs = mvue + beta * z

        def Afun(v):
            return A_adj_A(v) + beta * v

        x_new = cg_solve(Afun, rhs, x0=x, mask=mask, max_iter=cg_iters)

        # --- Update variables ---
        x_prev = x
        x = x_new

    # ------------------------------------------------------------------
    # Final data‑consistency refinement (pure least‑squares)
    # ------------------------------------------------------------------
    with torch.no_grad():
        clip_max = mvue.abs().max().item() * 2.0   # plausible dynamic range
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clip_max, clip_max)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_max, neginf=-clip_max)

    # ------------------------------------------------------------------
    # Return result (already inside support)
    # ------------------------------------------------------------------
    return {"recon": x}