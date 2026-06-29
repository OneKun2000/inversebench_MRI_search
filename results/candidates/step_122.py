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

    # Coil sensitivity support mask – outside this region the image is unconstrained
    maps = forward_op.maps                                # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                    # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)           # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Parameters for the diffusion-guided Tikhonov scheme
    # ------------------------------------------------------------------
    T = 30                         # number of diffusion steps
    sigma_max = 50.0               # initial noise level
    sigma_min = net.sigma_min      # ≈ 0.02
    cg_iters = 10                  # conjugate‑gradient iterations per step

    # Geometric schedule (decreasing)
    steps = torch.linspace(0.0, 1.0, T + 1, device=device)
    sigmas = sigma_max * (sigma_min / sigma_max) ** steps  # (T+1,)
    # We will use sigmas[1:] so that the first sigma is < sigma_max
    sigmas = sigmas[1:]           # length T, from sigma_max*(sigma_min/sigma_max)^(1/(T+1)) down to sigma_min

    # ------------------------------------------------------------------
    # 3. Initialization: start from the zero‑filled adjoint
    # ------------------------------------------------------------------
    x = mvue.clone()               # (1,2,320,320)
    x = x * support_2ch

    # Pre‑compute A^H y (already given as mvue) for later use in the RHS
    AH_y = mvue

    # ------------------------------------------------------------------
    # 4. Diffusion steps with Tikhonov‑regularized data projection
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(T):
            sigma = sigmas[i]
            lambda_reg = 1.0 / (2.0 * sigma.item() ** 2)   # Tikhonov weight

            # ---- Denoising: apply the diffusion prior ----
            x_den = net(x, sigma.unsqueeze(0))              # D(x, sigma)
            x_den = torch.nan_to_num(x_den, nan=0.0)

            # ---- Solve (A^H A + lambda I) z = A^H y + lambda * x_den via CG ----
            # Right‑hand side
            rhs = AH_y + lambda_reg * x_den

            # Initial guess = current x
            z = x.detach().clone()
            # Compute residual: r = rhs - (A^H A z + lambda z)
            grad_z = forward_op.gradient(z, torch.zeros_like(observation))  # = 2 A^H A z
            AHA_z = 0.5 * grad_z
            r = rhs - (AHA_z + lambda_reg * z)
            p = r.clone()
            r_dot_r = torch.sum(r * r)                      # real inner product

            for k in range(cg_iters):
                # Compute A^H A p
                grad_p = forward_op.gradient(p, torch.zeros_like(observation))
                AHA_p = 0.5 * grad_p
                Ap = AHA_p + lambda_reg * p

                p_dot_Ap = torch.sum(p * Ap)
                if p_dot_Ap.abs() < 1e-12:
                    break

                alpha = r_dot_r / p_dot_Ap
                z = z + alpha * p
                r = r - alpha * Ap

                new_r_dot_r = torch.sum(r * r)
                beta = new_r_dot_r / (r_dot_r + 1e-12)
                p = r + beta * p
                r_dot_r = new_r_dot_r

            # Mask the updated image and assign to x
            x = z * support_2ch

        # ------------------------------------------------------------------
        # 5. Final light denoising to remove any residual high‑frequency noise
        # ------------------------------------------------------------------
        x = net(x, torch.as_tensor(sigma_min, device=device))
        x = torch.nan_to_num(x, nan=0.0)
        x = x * support_2ch

    return {"recon": x}