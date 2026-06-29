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
    maps = forward_op.maps                     # (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()         # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1) # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. ADMM parameters
    # ------------------------------------------------------------------
    N = 30                       # number of ADMM iterations
    sigma_max = 8.0              # initial denoiser noise level
    sigma_min = 0.02             # final denoiser noise level (net.sigma_min ~ 0.02)
    # Geometric schedule for sigma
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_schedule = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # Regularization parameter: rho = lambda / sigma^2
    lam = 0.1   # tunable scaling factor

    # ------------------------------------------------------------------
    # 3. Helper: A^H A (via forward_op.gradient)
    # ------------------------------------------------------------------
    def A_HA(x):
        # forward_op.gradient returns 2 * A^H (A x - 0) = 2 A^H A x
        return 0.5 * forward_op.gradient(x, torch.zeros_like(observation))

    # ------------------------------------------------------------------
    # 4. Conjugate Gradient for (A^H A + rho I) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, rho, x_init, max_iter=15, rtol=1e-5):
        x = x_init.clone()
        # r = b - (A^H A + rho I) x
        r = b - (A_HA(x) + rho * x)
        p = r.clone()
        rsold = torch.sum(r * r)   # works for real tensors (2 channels)
        for _ in range(max_iter):
            Ap = A_HA(p) + rho * p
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
    # 5. Initialisation
    # ------------------------------------------------------------------
    x = mvue.clone() * support_2ch   # data-consistent initialisation
    z = x.clone()                    # auxiliary variable
    u = torch.zeros_like(x)          # Lagrange multiplier scaled

    # ------------------------------------------------------------------
    # 6. Main ADMM loop
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(N):
            sigma = sigma_schedule[i].item()
            rho = lam / (sigma * sigma)

            # Denoising step (proximal map)
            # input to net: z + u (since ADMM: z = prox(x+u))
            zn = z + u
            # call denoiser with current sigma
            z_new = net(zn, torch.as_tensor(sigma, device=device).view(1))
            z_new = torch.nan_to_num(z_new, nan=0.0, posinf=100.0, neginf=-100.0)
            z_new = z_new * support_2ch
            z = z_new

            # Data consistency step: solve (A^H A + rho I) x = A^H y + rho (z - u)
            b = mvue + rho * (z - u)
            x = cg_solve(b, rho, x, max_iter=15, rtol=1e-5)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

            # Update u
            u = u + (x - z)
            # optional: clip u to prevent blow-up
            u = torch.clamp(u, -100.0, 100.0)

    # ------------------------------------------------------------------
    # 7. Final data-consistency refinement (gradient descent)
    # ------------------------------------------------------------------
    refine_steps = 10
    step_size = 0.05
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x - step_size * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    return {"recon": x}