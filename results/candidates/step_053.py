import torch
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
    # Constants and parameters
    # ------------------------------------------------------------------
    gamma_init   = 0.02          # Tikhonov regularisation for initial CG
    n_init_cg    = 20            # CG iterations for initial reconstruction
    n_outer      = 30            # number of HQS outer loops
    n_inner_cg   = 10            # CG iterations per outer loop
    n_final_cg   = 20            # CG iterations for final refinement
    sigma_start  = net.sigma_data  # ≈ 0.5
    sigma_end    = net.sigma_min   # ≈ 0.02

    # Geometric schedule
    sigma_vals = sigma_start * (sigma_end / sigma_start) ** \
                 (torch.linspace(0., 1., n_outer, device=device))

    zero_obs = torch.zeros_like(observation)  # for computing A^H A

    # ------------------------------------------------------------------
    # Helper: conjugate gradient solver for (A^H A + beta I) x = b
    # ------------------------------------------------------------------
    def cg_solve(A_func, b, x0, max_iter, tol=1e-5):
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

    # ------------------------------------------------------------------
    # Precomputed right‑hand side A^H y
    # ------------------------------------------------------------------
    At_y = mvue.clone()

    # ------------------------------------------------------------------
    # Step 1 – Initial CG (regularised least squares)
    # ------------------------------------------------------------------
    def A_init(x):
        return 0.5 * forward_op.gradient(x, zero_obs) + gamma_init * x   # A^H A + gamma I

    with torch.no_grad():
        x = cg_solve(A_init, At_y, mvue, n_init_cg)
        x = x.clamp(-10., 10.)   # safety clip

    v = x.clone()   # auxiliary variable (denoised estimate)

    # ------------------------------------------------------------------
    # Step 2 – HQS main loop
    # ------------------------------------------------------------------
    for i in range(n_outer):
        sigma_i = sigma_vals[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device).clamp(net.sigma_min, net.sigma_max)

        # ----- Denoising (proximal of prior) -----
        with torch.no_grad():
            v = net(x, sigma_t)

        # ----- Data‑consistency step -----
        beta_i = 1.0 / (sigma_i * sigma_i + 1e-10)   # weight from HQS derivation
        rhs = At_y + beta_i * v

        def A_cons(z):
            return 0.5 * forward_op.gradient(z, zero_obs) + beta_i * z

        with torch.no_grad():
            x = cg_solve(A_cons, rhs, x, n_inner_cg)
            x = x.clamp(-10., 10.)

    # ------------------------------------------------------------------
    # Step 3 – Final data‑consistency refinement (no prior)
    # ------------------------------------------------------------------
    def A_pure(z):
        return 0.5 * forward_op.gradient(z, zero_obs)

    with torch.no_grad():
        x = cg_solve(A_pure, At_y, x, n_final_cg)
        x = x.clamp(-10., 10.)

    return {"recon": x}