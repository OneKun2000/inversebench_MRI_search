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

    # Coil sensitivity support mask (1, 2, 320, 320)
    maps = forward_op.maps
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)
    support = (maps_sq > 1e-8).float()
    support_2ch = support.expand(-1, 2, -1, -1)

    # ------------------------------------------------------------------
    # 2. Hyperparameters
    # ------------------------------------------------------------------
    T_dps = 80                        # diffusion steps
    sigma_max = 50.0
    sigma_min = net.sigma_min         # ≈ 0.02
    zeta0 = 0.3                       # base likelihood weight

    # PnP refinement schedule (geometric decrease)
    T_pnp = 30
    sigma_start = 0.2
    sigma_end = sigma_min

    # Data-consistency step size (small, because gradient scales with measurements)
    alpha = 0.05

    # Geometric noise sequence for DPS
    step = torch.linspace(0.0, 1.0, T_dps + 1, device=device)
    sigmas = sigma_max * (sigma_min / sigma_max) ** step   # (T_dps+1,)

    # Geometric noise sequence for PnP refinement
    step_pnp = torch.linspace(0.0, 1.0, T_pnp + 1, device=device)
    sigmas_pnp = sigma_start * (sigma_end / sigma_start) ** step_pnp   # (T_pnp+1,)
    # sigmas_pnp[0] = sigma_start, sigmas_pnp[-1] = sigma_end

    # ------------------------------------------------------------------
    # 3. Initialization: zero-filled adjoint + noise at sigma_max
    # ------------------------------------------------------------------
    noise = torch.randn_like(mvue) * sigma_max
    x = mvue + noise
    x = x * support_2ch

    # ------------------------------------------------------------------
    # 4. Reverse diffusion (DPS) with adaptive likelihood guidance
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(T_dps):
            sigma_cur = sigmas[i]
            sigma_next = sigmas[i + 1]

            # ---- Score via denoiser ----
            sigma_t = torch.as_tensor(sigma_cur, device=device)
            den = net(x, sigma_t)                     # D(x, sigma_cur)
            den = torch.nan_to_num(den, nan=0.0, posinf=1e2, neginf=-1e2)
            score = (den - x) / (sigma_cur ** 2)

            # ---- Likelihood gradient ----
            grad_data = forward_op.gradient(x, observation)
            grad_data = torch.nan_to_num(grad_data, nan=0.0, posinf=1e4, neginf=-1e4)
            ll_grad = -0.5 * grad_data               # Aᵐ(y - A x)

            # ---- Weighted combination ----
            zeta = zeta0 / sigma_cur
            velocity = score + zeta * ll_grad

            # ---- Euler step ----
            dt = sigma_cur ** 2 - sigma_next ** 2
            x = x + dt * velocity
            x = torch.nan_to_num(x, nan=0.0, posinf=1e2, neginf=-1e2)
            x = x * support_2ch

        # ------------------------------------------------------------------
        # 5. PnP–HQS refinement with decreasing noise schedule
        # ------------------------------------------------------------------
        for i in range(T_pnp):
            sigma_cur_pnp = sigmas_pnp[i]          # current noise level for denoiser
            sigma_next_pnp = sigmas_pnp[i + 1]     # next (lower) noise level

            # ---- Data-consistency gradient descent ----
            grad_data = forward_op.gradient(x, observation)
            grad_data = torch.nan_to_num(grad_data, nan=0.0, posinf=1e4, neginf=-1e4)
            x = x - alpha * grad_data
            x = torch.nan_to_num(x, nan=0.0, posinf=1e2, neginf=-1e2)
            x = x * support_2ch

            # ---- Denoising (proximal) step ----
            sigma_t = torch.as_tensor(sigma_cur_pnp, device=device)
            x = net(x, sigma_t)
            x = torch.nan_to_num(x, nan=0.0, posinf=1e2, neginf=-1e2)
            x = x * support_2ch

        # Final output – enforce support
        recon = x * support_2ch

    return {"recon": recon}