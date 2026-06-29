import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # ------------------------------------------------------------------
    # Support mask (region where coil sensitivities are non‑zero)
    # ------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                       # (1, C, 320, 320)
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        support_mask = support.expand(-1, 2, -1, -1)     # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # Pre‑compute constant quantities
    # ------------------------------------------------------------------
    At_y = mvue.clone()                                   # A^H y
    zero_obs = torch.zeros_like(observation)              # zero observation for Hessian

    # ------------------------------------------------------------------
    # Conjugate Gradient solver with support projection
    # ------------------------------------------------------------------
    def conjugate_gradient(A_func, b, x0, max_iter=10, tol=1e-6):
        x = x0.clone()
        r = b - A_func(x)
        p = r.clone()
        rs_old = (r * r).sum()
        for _ in range(max_iter):
            Ap = A_func(p)
            pAp = (p * Ap).sum()
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = (r * r).sum()
            if rs_new < tol:
                break
            beta = rs_new / rs_old
            p = r + beta * p
            rs_old = rs_new
            # project iterates onto support to avoid drift
            x = x * support_mask
        return x * support_mask

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    num_outer      = 20          # HQS outer iterations
    cg_inner       = 5           # CG steps per outer iteration
    cg_init        = 10          # CG steps for initial reconstruction
    cg_final       = 15          # CG steps for final refinement
    sigma_start    = 1.0         # initial denoising level
    sigma_end      = float(net.sigma_min)   # final denoising level (~0.02)
    gamma_init     = 0.01        # Tikhonov for initial step

    # geometric sigma schedule
    log_sigma_sched = torch.linspace(
        sigma_start, sigma_end, num_outer, device=device
    ).log()   # actually geometric in sigma, so we can use .log()
    sigma_sched = log_sigma_sched.exp()

    # ------------------------------------------------------------------
    # Step 1: Initial least‑squares (mild regularization)
    # ------------------------------------------------------------------
    def A_init(z):
        return 0.5 * forward_op.gradient(z, zero_obs) + gamma_init * z
    with torch.no_grad():
        x = conjugate_gradient(A_init, At_y, mvue, max_iter=cg_init)
        x = x * support_mask

    # ------------------------------------------------------------------
    # Step 2: Half‑quadratic splitting (HQS) loop
    # ------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        beta_i  = 1.0 / (sigma_i * sigma_i)           # data‑consistency weight

        # --- Denoising (proximal of prior) ---
        sigma_t = torch.as_tensor(sigma_i, device=device).clamp(
            net.sigma_min, net.sigma_max
        )
        with torch.no_grad():
            v = net(x, sigma_t)
            v = v * support_mask

        # --- Data‑consistency (CG) ---
        rhs = At_y + beta_i * v
        def A_consistency(z):
            return 0.5 * forward_op.gradient(z, zero_obs) + beta_i * z
        with torch.no_grad():
            x = conjugate_gradient(A_consistency, rhs, x0=x, max_iter=cg_inner)
            x = x * support_mask

    # ------------------------------------------------------------------
    # Step 3: Final data‑consistency refinement (no prior)
    # ------------------------------------------------------------------
    def A_final(z):
        return 0.5 * forward_op.gradient(z, zero_obs)
    with torch.no_grad():
        x = conjugate_gradient(A_final, At_y, x0=x, max_iter=cg_final)
        x = x * support_mask

    # ------------------------------------------------------------------
    # Return
    # ------------------------------------------------------------------
    return {"recon": x}