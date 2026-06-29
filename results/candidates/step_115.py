import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask
    maps = forward_op.maps                               # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                   # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)          # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Hyper‑parameters
    # ------------------------------------------------------------------
    N_outer = 25                     # number of outer (sigma) steps
    max_cg_iter = 8                  # CG iterations per outer step
    final_cg_iter = 30               # CG iterations for final refinement
    sigma_max = 50.0                 # initial noise level (as in EDM)
    sigma_min = net.sigma_min        # ≈ 0.02
    final_rho = 1e-6                 # very small regularisation for final solve

    # Geometric schedule for sigma
    step = torch.linspace(0.0, 1.0, N_outer + 1, device=device)
    sigma_vals = sigma_max * (sigma_min / sigma_max) ** step   # (N_outer+1,)
    # We use sigma_vals[0]...sigma_vals[N_outer-1] as the noise levels;
    # the last entry is sigma_min but we stop one before.

    # ------------------------------------------------------------------
    # 3. Initialisation
    # ------------------------------------------------------------------
    z = mvue.clone()                # start from the adjoint estimate
    z = z * support_2ch

    # ------------------------------------------------------------------
    # 4. CG solver (defined inside to capture forward_op, mvue, etc.)
    # ------------------------------------------------------------------
    def cg_solve(rhs, rho, max_iters, tol=1e-5):
        """
        Solve (A^H A + rho*I) x = rhs via CG.
        rhs, x: (1,2,320,320) tensors on device.
        forward_op is used to compute A^H A via gradient.
        """
        x = rhs.clone()   # initial guess (zero is also fine)
        # preconditioner: simple diagonal scaling (good enough)
        # Actually we can just use identity preconditioner.
        r = rhs - (0.5 * forward_op.gradient(x, torch.zeros_like(observation)) + rho * x)
        p = r.clone()
        rsold = (r * r).sum()
        for it in range(max_iters):
            Ap = 0.5 * forward_op.gradient(p, torch.zeros_like(observation)) + rho * p
            alpha = rsold / (p * Ap).sum()
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if rsnew.sqrt() < tol:
                break
            beta = rsnew / rsold
            p = r + beta * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # 5. Outer loop: decreasing sigma, alternate data consistency and denoising
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(N_outer):
            sigma = sigma_vals[i]
            rho = 1.0 / (sigma ** 2)      # Tikhonov parameter (DPIR convention)
            rhs = mvue + rho * z          # A^H y + rho * z_prev
            # Solve (A^H A + rho I) x = rhs
            x = cg_solve(rhs, rho, max_cg_iter)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            # Denoise
            z = net(x, sigma.unsqueeze(0))   # shape (1,) sigma tensor
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
            z = z * support_2ch

        # ------------------------------------------------------------------
        # 6. Final data‑consistency refinement (very weak regularisation)
        # ------------------------------------------------------------------
        rhs_final = mvue + final_rho * z
        recon = cg_solve(rhs_final, final_rho, final_cg_iter, tol=1e-6)
        recon = torch.nan_to_num(recon, nan=0.0, posinf=100.0, neginf=-100.0)
        recon = recon * support_2ch

    return {"recon": recon}