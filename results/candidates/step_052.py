import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -------------------------------------------------------------------------
    # Unpack inputs
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # Coil support mask (region where coil sensitivity is non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        # maps is complex (1, C, 320, 320)
        coil_maps = forward_op.maps
        # sum of squares over coils
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # broadcast to (1,2,320,320) – same mask for real and imag
        support_mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Helper functions
    # -------------------------------------------------------------------------
    def conjugate_gradient(A_func, b, x0, max_iter=12, tol=1e-6):
        """Solve A_func(x) = b with initial guess x0."""
        x = x0.clone().contiguous()
        r = b - A_func(x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = A_func(p)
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

    # Precompute constant A^H y (given as mvue) and zero observation for Hessian
    At_y = mvue.clone()
    zero_obs = torch.zeros_like(observation)

    def Hessian_plus_beta(x, beta):
        # (A^H A + beta I) x = 0.5 * gradient(x, zero_obs) + beta * x
        return 0.5 * forward_op.gradient(x, zero_obs) + beta * x

    # -------------------------------------------------------------------------
    # Parameters
    # -------------------------------------------------------------------------
    num_outer      = 25                # outer HQS iterations
    inner_cg_iters = 6                 # CG iterations per outer step
    init_cg_iters  = 12               # CG iterations for initial reconstruction
    final_cg_iters = 15               # CG iterations for final refinement

    sigma_start = 2.0                 # initial denoising level (strong regularization)
    sigma_end   = net.sigma_min + 0.01  # avoid going exactly to sigma_min (numerical safety)
    # geometric schedule
    log_sigma_start = math.log(sigma_start)
    log_sigma_end   = math.log(sigma_end)
    sigma_sched = torch.linspace(log_sigma_start, log_sigma_end, num_outer, device=device).exp()

    # -------------------------------------------------------------------------
    # Step 1: Initial reconstruction via CG on a slightly regularized least‑squares
    # Solve (A^H A + gamma I) x = A^H y, with gamma = 0.005 (light Tikhonov)
    # -------------------------------------------------------------------------
    gamma_init = 0.005
    def A_init(x):
        return 0.5 * forward_op.gradient(x, zero_obs) + gamma_init * x
    b_init = At_y
    with torch.no_grad():
        x = conjugate_gradient(A_init, b_init, mvue, max_iter=init_cg_iters)
        # enforce support
        x = x * support_mask

    # -------------------------------------------------------------------------
    # Step 2: Main HQS loop (alternating data‑consistency and denoising)
    # -------------------------------------------------------------------------
    v = x.clone()   # auxiliary variable (denoised estimate)

    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)
        # data‑consistency weight
        beta_i = 1.0 / (sigma_i * sigma_i)

        # --- Denoising step (proximal of prior) ---
        with torch.no_grad():
            v = net(x, sigma_t)
            v = v * support_mask

        # --- Data‑consistency step ---
        # Solve (A^H A + beta I) x = A^H y + beta * v
        rhs = At_y + beta_i * v
        def A_consistency(z):
            return 0.5 * forward_op.gradient(z, zero_obs) + beta_i * z

        with torch.no_grad():
            x = conjugate_gradient(A_consistency, rhs, x0=x, max_iter=inner_cg_iters)
            x = x * support_mask

    # -------------------------------------------------------------------------
    # Step 3: Final data‑consistency refinement (no prior)
    # Solve (A^H A) x = A^H y using CG (equivalent to least‑squares)
    # -------------------------------------------------------------------------
    def A_pure(z):
        return 0.5 * forward_op.gradient(z, zero_obs)
    with torch.no_grad():
        x = conjugate_gradient(A_pure, At_y, x0=x, max_iter=final_cg_iters)
        x = x * support_mask

    # -------------------------------------------------------------------------
    # Return result
    # -------------------------------------------------------------------------
    return {"recon": x}