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
    # 2. Diffusion / ADMM parameters
    # ------------------------------------------------------------------
    N = 50                       # number of steps per run
    sigma_max = 8.0              # initial noise level
    sigma_min = 0.02             # final noise level (net.sigma_min)
    lam = 0.2                    # data-consistency strength  lambda = rho * sigma^2
    M = 4                        # number of independent runs (ensemble)

    # Geometric schedule for sigma (shared across runs)
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_schedule = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # ------------------------------------------------------------------
    # 3. Helper: CG solver for (A^H A + rho I) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, rho, x_init, max_iter=15, rtol=1e-6):
        x = x_init.clone()
        # r = b - (A^H A + rho I) x
        # A^H A x = 0.5 * forward_op.gradient(x, zeros)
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
    # 4. Multiple independent runs
    # ------------------------------------------------------------------
    reconstructions = []

    for run in range(M):
        # Use a different random seed for each run to create diversity
        torch.manual_seed(run)
        # Start from the zero-filled adjoint (aliased) – a sensible starting point
        x = mvue.clone() * support_2ch

        # Use a noise generator to avoid interfering with global state
        rng = torch.Generator(device=device).manual_seed(run * 1000 + 42)

        with torch.no_grad():
            for i in range(N):
                sigma = sigma_schedule[i].item()
                rho = lam / (sigma * sigma)

                # 1) Add Gaussian noise to current estimate to simulate a diffusion step
                noise = torch.randn_like(x, generator=rng)
                x_noisy = x + sigma * noise

                # 2) Denoise using the pre-trained diffusion prior
                z = net(x_noisy, torch.as_tensor(sigma, device=device).view(1))
                z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
                z = z * support_2ch

                # 3) Data consistency: solve (A^H A + rho I) x = A^H y + rho * z
                #    A^H y is exactly mvue (zero-filled adjoint)
                b = mvue + rho * z
                x = cg_solve(b, rho, x, max_iter=15, rtol=1e-6)
                x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
                x = x * support_2ch

        reconstructions.append(x)

    # ------------------------------------------------------------------
    # 5. Ensemble average of all runs → reduces variance (approximates posterior mean)
    # ------------------------------------------------------------------
    recon = torch.stack(reconstructions, dim=0).mean(dim=0)

    # ------------------------------------------------------------------
    # 6. Optional final gradient-descent refinement for extra data consistency
    # ------------------------------------------------------------------
    refine_steps = 10
    step_size = 0.05
    for _ in range(refine_steps):
        grad = forward_op.gradient(recon, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
        recon = recon - step_size * grad
        recon = torch.nan_to_num(recon, nan=0.0, posinf=100.0, neginf=-100.0)
        recon = recon * support_2ch

    return {"recon": recon}