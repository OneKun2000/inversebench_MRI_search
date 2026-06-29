import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -----------------------------------------------------------------
    # Unpack inputs
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -----------------------------------------------------------------
    # Coil support mask (region where sensitivity maps are non‑zero)
    # -----------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320)
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        support_mask = support.expand(-1, 2, -1, -1)    # (1, 2, 320, 320)

    # -----------------------------------------------------------------
    # Helper: zero observation (for computing A^H A x)
    # -----------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    # -----------------------------------------------------------------
    # CG solver for (A^H A + beta*I) x = b
    # -----------------------------------------------------------------
    def cg_solve(b, x0, beta, max_iter=12, tol=1e-6):
        x = x0.clone().contiguous()
        # residual r = b - (A^H A + beta I) x
        Ax = 0.5 * forward_op.gradient(x, zero_obs) + beta * x
        r = b - Ax
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = 0.5 * forward_op.gradient(p, zero_obs) + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            beta_cg = rs_new / rs_old
            p = r + beta_cg * p
            rs_old = rs_new
        return x

    # -----------------------------------------------------------------
    # Pre‑compute A^H y (given as mvue)
    # -----------------------------------------------------------------
    At_y = mvue.clone()

    # -----------------------------------------------------------------
    # Parameters
    # -----------------------------------------------------------------
    n_outer      = 30               # HQS outer iterations
    cg_inner     = 8                # CG iterations per outer step
    cg_init      = 15               # CG iterations for initial solve
    cg_final     = 20               # CG iterations for final refinement

    sigma_start  = 20.0             # high sigma → strong denoising
    sigma_end    = net.sigma_min + 0.01   # avoid sigma_min exactly

    # Geometric schedule
    log_start = math.log(sigma_start)
    log_end   = math.log(sigma_end)
    sigma_sched = torch.linspace(log_start, log_end, n_outer, device=device).exp()

    # -----------------------------------------------------------------
    # Step 1: Initial reconstruction via Tikhonov‑regularised CG
    #         Solve (A^H A + gamma I) x = A^H y,  gamma = 0.01
    # -----------------------------------------------------------------
    gamma_init = 0.01
    b_init = At_y
    x0 = mvue.clone()
    def A_init(x):
        return 0.5 * forward_op.gradient(x, zero_obs) + gamma_init * x
    with torch.no_grad():
        x = cg_solve(b_init, x0, gamma_init, max_iter=cg_init)

    # -----------------------------------------------------------------
    # Step 2: Main HQS loop
    #         For each sigma, denoise then solve data‑consistency
    # -----------------------------------------------------------------
    for i in range(n_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)

        # ----- Denoising step (proximal of prior) -----
        with torch.no_grad():
            z = net(x, sigma_t)          # E[x | x + sigma*eps]

        # ----- Data‑consistency step -----
        beta = 1.0 / (sigma_i * sigma_i)   # weighting parameter
        rhs = At_y + beta * z
        with torch.no_grad():
            x = cg_solve(rhs, x0=x, beta=beta, max_iter=cg_inner)

    # -----------------------------------------------------------------
    # Step 3: Final data‑consistency refinement (no prior)
    #         Solve (A^H A) x = A^H y using CG inside support mask
    # -----------------------------------------------------------------
    def A_pure(x):
        return 0.5 * forward_op.gradient(x, zero_obs)
    with torch.no_grad():
        x = cg_solve(At_y, x0=x, beta=0.0, max_iter=cg_final)

    # Enforce coil support (required by evaluation metric)
    x = x * support_mask

    # -----------------------------------------------------------------
    # Return final reconstruction
    # -----------------------------------------------------------------
    return {"recon": x}