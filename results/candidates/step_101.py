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

    # Coil‑sensitivity support mask – outside this region the image is not constrained
    maps = forward_op.maps                               # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                   # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)         # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Hyper‑parameters
    # ------------------------------------------------------------------
    T = 100                      # number of reverse diffusion steps
    sigma_max = 50.0             # initial noise level
    sigma_min = net.sigma_min    # ≈ 0.02
    zeta_base = 0.05             # base likelihood weight (scaled adaptively)
    gd_step = 0.05               # gradient‑descent step size for refinement
    gd_iters = 30                # number of gradient‑descent iterations
    final_denoise_sigma = 0.05   # mild denoising after refinement

    # Geometric noise schedule
    step = torch.linspace(0., 1., T + 1, device=device)
    sigmas = sigma_max * (sigma_min / sigma_max) ** step   # (T+1,)

    # ------------------------------------------------------------------
    # 3. Initialisation: zero‑filled adjoint + noise at σ_max
    # ------------------------------------------------------------------
    noise = torch.randn_like(mvue) * sigma_max
    x = mvue + noise
    x = x * support_2ch

    # ------------------------------------------------------------------
    # 4. Reverse diffusion with adaptive measurement guidance
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(T):
            sigma_cur = sigmas[i]
            sigma_next = sigmas[i + 1]

            # ---- Score via denoiser ----
            den = net(x, sigma_cur.unsqueeze(0))          # D(x, σ)
            den = torch.nan_to_num(den, nan=0.0, posinf=100.0, neginf=-100.0)
            score = (den - x) / (sigma_cur ** 2)

            # ---- Likelihood gradient ----
            grad_data = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax – y)
            ll_grad = -0.5 * grad_data                        # Aᴴ(y – Ax)
            ll_grad = torch.nan_to_num(ll_grad, nan=0.0, posinf=1e4, neginf=-1e4)

            # ---- Adaptive likelihood weight (more weight at low σ) ----
            zeta = min(1.0, zeta_base * (sigma_max / sigma_cur))

            # ---- Update ----
            dt = sigma_cur ** 2 - sigma_next ** 2
            x = x + dt * (score + zeta * ll_grad)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

        # ------------------------------------------------------------------
        # 5. Data‑consistency refinement (gradient descent)
        # ------------------------------------------------------------------
        for _ in range(gd_iters):
            grad = forward_op.gradient(x, observation)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x - gd_step * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

        # ------------------------------------------------------------------
        # 6. Final mild denoising to remove any residual high‑frequency noise
        # ------------------------------------------------------------------
        x = net(x, torch.as_tensor(final_denoise_sigma, device=device))
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    recon = x
    return {"recon": recon}