import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract inputs and precompute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask – only pixels where the maps are non‑zero
    # are constrained by the measurements.
    maps = forward_op.maps                                # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()                   # binary support
    support_2ch = support.expand(-1, 2, -1, -1)          # (1, 2, 320, 320)

    # Zero observation for computing the AᴴA part of the Hessian
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 2. Conjugate‑gradient solver for (AᴴA + ρI) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, rho, x0, n_iter=20):
        x = x0.clone()
        # residual = b - (AᴴA + ρI)x0
        r = b - (0.5 * forward_op.gradient(x, zero_obs) + rho * x)
        p = r.clone()
        rsq = torch.sum(r ** 2)
        for _ in range(n_iter):
            # Hessian applied to p
            Hp = 0.5 * forward_op.gradient(p, zero_obs) + rho * p
            alpha = rsq / torch.sum(p * Hp)
            x = x + alpha * p
            r = r - alpha * Hp
            rsq_new = torch.sum(r ** 2)
            if rsq_new < 1e-12:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return x

    # ------------------------------------------------------------------
    # 3. Algorithm parameters
    # ------------------------------------------------------------------
    n_outer = 20                     # number of outer HQS iterations
    cg_iters = 20                    # CG iterations per outer step
    final_cg_iters = 30              # CG iterations for the final least‑squares solve
    final_rho = 1e-6                 # tiny regulariser for the final solve

    # Noise schedule (geometric)
    sigma_start = 10.0
    sigma_end = 0.05
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** t   # (n_outer,)

    # ------------------------------------------------------------------
    # 4. Main iterative reconstruction (HQS)
    # ------------------------------------------------------------------
    x = mvue.clone()                 # initialisation with the adjoint estimate
    with torch.no_grad():
        for i in range(n_outer):
            sigma = sigma_sched[i]   # scalar

            # --- Denoising (diffusion prior) ---
            z = net(x, sigma.unsqueeze(0))
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
            z = z * support_2ch

            # --- Data consistency ---
            rho = 1.0 / (sigma ** 2)   # penalty parameter
            rhs = mvue + rho * z       # right‑hand side = Aᴴy + ρz
            x = cg_solve(rhs, rho, x, n_iter=cg_iters)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # ------------------------------------------------------------------
    # 5. Final least‑squares refinement (pure data consistency)
    # ------------------------------------------------------------------
    # Solve (AᴴA + εI)x = Aᴴy  with ε = final_rho
    rhs_final = mvue
    x = cg_solve(rhs_final, final_rho, x, n_iter=final_cg_iters)
    x = torch.nan_to_num(x, nan=0.0)
    x = x * support_2ch

    recon = x * support_2ch
    return {"recon": recon}