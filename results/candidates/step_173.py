import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    #  1.  Extract inputs and auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask
    maps = forward_op.maps                         # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1,1,320,320)
    support = (maps_sq > 1e-8).float()
    support_2ch = support.expand(-1, 2, -1, -1)   # (1,2,320,320)

    # ------------------------------------------------------------------
    #  2.  Parameters
    # ------------------------------------------------------------------
    N_outer = 30                # number of ADMM steps
    sigma_max = 100.0           # initial denoiser noise level
    sigma_min = 0.05            # final denoiser noise level (above net.sigma_min)
    rho = 0.05                  # ADMM penalty parameter (constant)

    # Geometric schedule for sigma (decreasing)
    t = torch.linspace(1.0, 0.0, N_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # ------------------------------------------------------------------
    #  3.  Helper operators
    # ------------------------------------------------------------------
    AHy = mvue                         # A^H y, shape (1,2,320,320)
    zero_obs = torch.zeros_like(observation)

    def A_HA(v):
        """Return A^H A v  (scaled appropriately from the gradient of ||A· - obs||²)"""
        return 0.5 * forward_op.gradient(v, zero_obs)

    def normal_operator(v, lam):
        """Return (A^H A + λI) v"""
        return A_HA(v) + lam * v

    # ------------------------------------------------------------------
    #  4.  Conjugate Gradient solver for (A^H A + λI) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, lam, x_init, max_iter=20, rtol=1e-5):
        x = x_init.clone()
        r = b - normal_operator(x, lam)
        p = r.clone()
        rsold = (r * r).sum()          # squared norm, flatten implicitly
        for _ in range(max_iter):
            Ap = normal_operator(p, lam)
            pAp = (p * Ap).sum()
            if pAp.abs() < 1e-12:      # avoid division by zero
                break
            alpha = rsold / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            # stop when relative residual is small
            if rsnew.sqrt() < rtol * (b.numel() ** 0.5):
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    #  5.  ADMM iterations
    # ------------------------------------------------------------------
    x = AHy * support_2ch               # initialisation
    v = x.clone()
    u = torch.zeros_like(x)

    with torch.no_grad():
        for i in range(N_outer):
            sigma_val = sigma_sched[i].item()
            # clamp sigma to the valid range of the denoiser
            sigma_val = max(sigma_val, net.sigma_min)
            sigma_val = min(sigma_val, net.sigma_max)
            sigma_t = torch.as_tensor(sigma_val, device=device)

            # --- x-update: (A^H A + ρI) x = A^H y + ρ (v - u) ---
            b = AHy + rho * (v - u)
            x = cg_solve(b, rho, x, max_iter=20, rtol=1e-5)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

            # --- v-update: denoising (prior step) ---
            v = net(x + u, sigma_t)
            v = torch.nan_to_num(v, nan=0.0, posinf=100.0, neginf=-100.0)
            v = v * support_2ch

            # --- u-update: Lagrange multiplier ---
            u = u + (x - v)
            u = torch.nan_to_num(u, nan=0.0, posinf=100.0, neginf=-100.0)

        # ------------------------------------------------------------------
        #  6.  Final data‑consistency refinement (conjugate gradient)
        # ------------------------------------------------------------------
        # Solve A^H A x = A^H y with a tiny regularisation to ensure
        # a positive‑definite system (1e-6).
        lam_final = 1e-6
        x = cg_solve(AHy, lam_final, x, max_iter=100, rtol=1e-6)
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    recon = x
    return {"recon": recon}