import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract inputs and auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity mask (region where maps are non‑zero)
    maps = forward_op.maps                          # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                       # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)              # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. ADMM parameters
    # ------------------------------------------------------------------
    N        = 50                     # number of ADMM iterations
    rho      = 0.2                    # fixed penalty parameter
    sigma_max = 20.0                  # initial denoising strength
    sigma_min = 0.023                 # final denoising strength (> net.sigma_min ≈ 0.02)
    max_cg   = 20                     # CG iterations per ADMM step
    cg_tol   = 1e-5

    # Geometric schedule for sigma
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_schedule = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # ------------------------------------------------------------------
    # 3. Pre‑computed quantities
    # ------------------------------------------------------------------
    zeros_obs = torch.zeros_like(observation)   # for A^HA computation
    AHy = mvue                                   # A^H y is exactly the adjoint estimate

    # ------------------------------------------------------------------
    # 4. Conjugate Gradient solver for (A^HA + ρI) x = b
    # ------------------------------------------------------------------
    def A_HA_plus_rhoI(v):
        # gradient(v, zeros) = 2 * A^H A v  →  A^H A v = gradient(v, zeros) / 2
        AHA_v = forward_op.gradient(v, zeros_obs) * 0.5
        return AHA_v + rho * v

    def cg_solve(b, x_init):
        x = x_init.clone()
        r = b - A_HA_plus_rhoI(x)
        p = r.clone()
        rsold = r.flatten().norm() ** 2

        for _ in range(max_cg):
            Ap = A_HA_plus_rhoI(p)
            alpha = rsold / (p.flatten().norm() ** 2 + 1e-12)   # using p^T A p, but careful: A_HA_plus_rhoI is symmetric positive definite
            # Actually use alpha = rsold / (p^T Ap)
            pAp = torch.sum(p.flatten() * Ap.flatten())
            alpha = rsold / (pAp + 1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = r.flatten().norm() ** 2
            if rsnew.sqrt() < cg_tol:
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # 5. ADMM iteration (all inside torch.no_grad())
    # ------------------------------------------------------------------
    x = mvue.clone() * support_2ch          # initial reconstruction
    z = x.clone()                           # auxiliary variable
    u = torch.zeros_like(x)                 # scaled dual variable

    with torch.no_grad():
        for i in range(N):
            sigma = sigma_schedule[i]

            # --- x-update: solve (A^HA + ρI) x = AHy + ρ(z - u) ---
            b = AHy + rho * (z - u)
            x = cg_solve(b, x_init=x)

            # --- z-update: proximal (denoising) step ---
            v = x + u
            z = net(v, sigma.expand(1).to(device))
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)

            # --- u-update ---
            u = u + (x - z)

            # Apply support mask to all variables
            x = x * support_2ch
            z = z * support_2ch
            u = u * support_2ch

    # ------------------------------------------------------------------
    # 6. Final data‑consistency refinement (pure gradient descent)
    # ------------------------------------------------------------------
    refine_steps = 12
    lr = 0.05
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - lr * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    return {"recon": x}