import torch
import torch.nn.functional as F

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract arguments and auxiliary quantities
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
    # 2. Laplacian operator (linear, for TV regularisation)
    # ------------------------------------------------------------------
    def laplacian(x):
        """Compute the discrete Laplacian of a 2‑channel image.
        Uses reflection padding and a standard 3×3 kernel.
        The output has the same shape as the input.
        """
        kernel = torch.tensor([[[0,1,0],[1,-4,1],[0,1,0]]],
                              dtype=x.dtype, device=x.device).unsqueeze(0)  # (1,1,3,3)
        # Separate channels, apply kernel, then stack
        x_pad = F.pad(x, (1,1,1,1), mode='replicate')   # (1,2,322,322)
        # Convolution with groups=2
        lap = F.conv2d(x_pad, kernel.repeat(2,1,1,1), groups=2)  # (1,2,320,320)
        return lap   # positive Laplacian (difference from neighbours)

    # ------------------------------------------------------------------
    # 3. Conjugate Gradient solver for (AᴴA + ρI + α*Lap) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, rho, alpha, x_init, max_iter=15, rtol=1e-5):
        x = x_init.clone()
        # Compute residual
        # r = b - (AᴴA + ρI + α*Lap) x
        def apply_A_plus_reg(x):
            # AᴴA x
            AHA = forward_op.gradient(x, torch.zeros_like(observation)) * 0.5
            rho_x = rho * x
            lap_x = laplacian(x)
            return AHA + rho_x + alpha * lap_x

        r = b - apply_A_plus_reg(x)
        p = r.clone()
        rsold = torch.sum(r.conj() * r).real

        for _ in range(max_iter):
            Ap = apply_A_plus_reg(p)
            alpha_cg = rsold / (torch.sum(p.conj() * Ap).real + 1e-12)
            x = x + alpha_cg * p
            r = r - alpha_cg * Ap
            rsnew = torch.sum(r.conj() * r).real
            if rsnew.sqrt() < rtol:
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # 4. Hyper‑parameters
    # ------------------------------------------------------------------
    N = 30                       # outer iterations
    sigma_max = 10.0
    sigma_min = 0.03
    rho_factor = 0.5             # ρ = rho_factor / σ²
    alpha_tv = 0.05              # weight of isotropic TV (Laplacian prior)

    # Geometric schedule for σ
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_schedule = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # ------------------------------------------------------------------
    # 5. Initialisation
    # ------------------------------------------------------------------
    # Use the denoiser once at high noise to obtain a smooth warm‑start
    with torch.no_grad():
        x_init = net(mvue, sigma_schedule[0].expand(1).to(device))
    x = x_init * support_2ch
    u = torch.zeros_like(x)      # auxiliary variable for ADMM

    # ------------------------------------------------------------------
    # 6. PnP‑ADMM with TV regularisation
    # ------------------------------------------------------------------
    AHy = mvue   # Aᴴ y (the adjoint estimate)
    with torch.no_grad():
        for i in range(N):
            sigma = sigma_schedule[i]
            rho = rho_factor / (sigma ** 2)

            # ----- Denoising step (proximal on prior) -----
            z = net(x + u, sigma.expand(1).to(device))
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)

            # ----- Data‑consistency step (with TV regulariser) -----
            b = AHy + rho * (z - u)
            x = cg_solve(b, rho, alpha_tv, x, max_iter=12, rtol=1e-5)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

            # ----- Update dual variable -----
            u = u + (x - z)

    # ------------------------------------------------------------------
    # 7. Final data‑consistency refinement (pure gradient descent)
    # ------------------------------------------------------------------
    refine_steps = 15
    step_size = 0.05
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x - step_size * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    return {"recon": x}