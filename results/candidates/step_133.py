import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using a hybrid method:
    1. Reverse diffusion (ODE-based) with measurement guidance (DPS style)
       to sample from the posterior.
    2. Plug-and-Play refinement with a geometrically decreasing noise
       schedule to further enforce data consistency and suppress artifacts.
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask
    maps = forward_op.maps                               # (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                    # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)           # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Hyper‑parameters
    # ------------------------------------------------------------------
    # Reverse diffusion (ODE)
    T = 150                       # number of reverse steps
    sigma_max = 60.0              # initial noise level
    sigma_min = net.sigma_min     # ≈ 0.02
    zeta0 = 0.8                   # base likelihood weight (scaled by 1/sigma)

    # Plug‑and‑play refinement
    n_pnp = 30                    # number of PnP outer iterations
    pnp_lr = 0.15                 # step size for data‑consistency gradient
    sigma_start = 0.12            # initial denoiser noise level
    sigma_end = net.sigma_min     # final noise level (≈0.02)

    # Final data‑consistency gradient descent
    n_final = 10
    final_lr = 0.05

    # ------------------------------------------------------------------
    # 3. Geometric noise schedule for reverse diffusion
    # ------------------------------------------------------------------
    step = torch.linspace(0.0, 1.0, T + 1, device=device)
    sigmas = sigma_max * (sigma_min / sigma_max) ** step   # (T+1,)

    # ------------------------------------------------------------------
    # 4. Initialisation: zero‑filled adjoint + noise at σ_max
    # ------------------------------------------------------------------
    noise = torch.randn_like(mvue) * sigma_max
    x = mvue + noise
    x = x * support_2ch

    # ------------------------------------------------------------------
    # 5. Reverse diffusion with measurement guidance
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(T):
            sigma_cur = sigmas[i]
            sigma_next = sigmas[i + 1]

            # Denoising (score approximation)
            den = net(x, torch.as_tensor(sigma_cur, device=device))
            den = torch.nan_to_num(den, nan=0.0, posinf=100.0, neginf=-100.0)
            score = (den - x) / (sigma_cur ** 2)

            # Likelihood gradient (A^H (y - A x))
            grad_data = forward_op.gradient(x, observation)
            ll_grad = -0.5 * grad_data
            ll_grad = torch.nan_to_num(ll_grad, nan=0.0, posinf=1e4, neginf=-1e4)

            # Adaptive guidance weight
            zeta = zeta0 / sigma_cur

            # Deterministic reverse‑ODE update
            dt = sigma_cur ** 2 - sigma_next ** 2
            x = x + dt * (score + zeta * ll_grad)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # ------------------------------------------------------------------
    # 6. Plug‑and‑Play refinement with decreasing noise schedule
    # ------------------------------------------------------------------
    sigma = sigma_start
    factor = (sigma_end / sigma_start) ** (1.0 / n_pnp)

    for _ in range(n_pnp):
        # Data‑consistency gradient step
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - pnp_lr * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

        # Denoising (proximal) step
        x = net(x, torch.as_tensor(sigma, device=device))
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

        # Decrease noise level
        sigma = max(sigma * factor, sigma_end)

    # ------------------------------------------------------------------
    # 7. Final data‑consistency gradient descent (no denoising)
    # ------------------------------------------------------------------
    for _ in range(n_final):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - final_lr * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    recon = x
    return {"recon": recon}