import torch

def solve(**kwargs):
    # Extract inputs
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask
    maps = forward_op.maps                          # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()              # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)     # (1, 2, 320, 320)

    # ADMM parameters
    N = 30                              # number of outer iterations
    sigma_max = 10.0                    # initial denoising noise level
    sigma_min = 0.02                    # final denoising noise level (>= net.sigma_min)
    rho = 0.5                           # ADMM penalty parameter (fixed)

    # Geometric schedule for sigma
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t

    # Precompute A^H y (the zero-filled adjoint) – this is exactly mvue
    AHy = mvue

    # Helper: compute (A^H A + rho I) p
    def AHA_plus_rhoI(p, rho_val):
        # forward_op.gradient(p, zero_obs) = 2 * A^H A p
        grad = forward_op.gradient(p, torch.zeros_like(observation))
        AHAp = 0.5 * grad          # A^H A p
        return AHAp + rho_val * p

    # Conjugate Gradient solver
    def cg_solve(b, rho_val, x_init, max_iter=10, rtol=1e-4):
        x = x_init.clone()
        r = b - AHA_plus_rhoI(x, rho_val)
        p = r.clone()
        rsold = torch.sum(r**2)
        for _ in range(max_iter):
            Ap = AHA_plus_rhoI(p, rho_val)
            alpha = rsold / (torch.sum(p * Ap) + 1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.sum(r**2)
            if rsnew.sqrt() < rtol:
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x

    # Initialize variables (warm-start with masked mvue)
    z = mvue.clone() * support_2ch           # auxiliary variable
    x = mvue.clone() * support_2ch           # denoised variable
    u = torch.zeros_like(x)                  # dual variable

    # ADMM main loop
    with torch.no_grad():
        for i in range(N):
            sigma = sigma_sched[i]

            # ---------- Data consistency substep ----------
            # Right-hand side: A^H y + rho * (x - u)
            rhs = AHy + rho * (x - u)

            # Solve (A^H A + rho I) z = rhs via CG, warm-start from previous z
            z = cg_solve(rhs, rho, z, max_iter=10, rtol=1e-4)
            z = z * support_2ch

            # ---------- Denoising substep ----------
            # Apply the diffusion denoiser
            sigma_tensor = sigma.expand(1).to(device)
            x = net(z, sigma_tensor)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

            # ---------- Dual update ----------
            u = u + (z - x)

    # Final data-consistency refinement (a few gradient steps)
    refine_steps = 10
    step_size = 0.05
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - step_size * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    # Output
    return {"recon": x}