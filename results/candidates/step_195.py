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

    # Coil sensitivity support mask
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()         # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1) # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Parameters
    # ------------------------------------------------------------------
    N = 30                      # number of ADMM / diffusion steps
    sigma_max = 10.0            # initial noise level
    sigma_min = 0.02            # final noise level (net.sigma_min)
    lam = 0.15                  # data‑consistency scaling factor

    # Geometric schedule for sigma
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_schedule = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # ------------------------------------------------------------------
    # 3. Helper: Conjugate Gradient for (A^H A + rho I) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, rho, x_init, max_iter=8, rtol=1e-5):
        x = x_init.clone()
        # r = b - (A^H A + rho I) x
        AHAx = 0.5 * forward_op.gradient(x, torch.zeros_like(observation))
        r = b - (AHAx + rho * x)
        p = r.clone()
        rsold = torch.sum(r * r)
        for _ in range(max_iter):
            Ap = 0.5 * forward_op.gradient(p, torch.zeros_like(observation)) + rho * p
            alpha = rsold / (torch.sum(p * Ap) + 1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.sum(r * r)
            if rsnew.sqrt() < rtol:
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # 4. Initialisation
    # ------------------------------------------------------------------
    x = mvue.clone() * support_2ch   # data‑consistent initialisation
    z = x.clone()                    # auxiliary variable
    u = torch.zeros_like(x)          # Lagrange multiplier (scaled)

    # ------------------------------------------------------------------
    # 5. Main ADMM loop with correct denoiser usage (noise injection)
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(N):
            sigma = sigma_schedule[i].item()
            rho = lam / (sigma * sigma)

            # a) Denoising step (proximal map) using the diffusion prior
            #    The latent variable (z+u) is a clean estimate; add noise to match sigma.
            noisy = (z + u) + sigma * torch.randn_like(x)
            z_new = net(noisy, torch.as_tensor(sigma, device=device).view(1))
            z_new = torch.nan_to_num(z_new, nan=0.0, posinf=100.0, neginf=-100.0)
            z_new = z_new * support_2ch

            # b) Data‑consistency step: solve (A^H A + rho I) x = mvue + rho*(z_new - u)
            b = mvue + rho * (z_new - u)
            x = cg_solve(b, rho, x, max_iter=8, rtol=1e-5)

            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

            # c) Update Lagrange multiplier
            u = u + (x - z_new)
            u = torch.clamp(u, -100.0, 100.0)

            # Prepare for next iteration
            z = z_new

    # ------------------------------------------------------------------
    # 6. Final gradient‑descent refinement for extra data consistency
    # ------------------------------------------------------------------
    step_size = 0.05
    for _ in range(10):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x - step_size * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    return {"recon": x}