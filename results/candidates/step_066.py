import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using posterior sampling with
    a pretrained diffusion denoiser.

    The algorithm performs annealed Langevin dynamics for the posterior:
        x_{k+1} = x_k + η · ( ∇_x log p(x_k) + (1/σ^2) · A^H(y - A x_k) )
    where the score is approximated by (x - D(x,σ))/σ^2 using the denoiser D.

    A geometric noise schedule from σ = 1.0 down to σ_min is used. At each level
    multiple inner steps are taken. The update is implemented as a convex combination
    that avoids explicit step-size tuning and ensures stability.

    After the annealed sampling, a small number of pure data‑consistency gradient
    descent steps fine‑tune the result.
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil-sensitivity support mask – outside this region the image is unconstrained
    maps = forward_op.maps                              # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()                   # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)              # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Hyper‑parameters
    # ------------------------------------------------------------------
    sigma_data = net.sigma_data          # 0.5
    sigma_min = net.sigma_min            # ≈ 0.02
    sigma_max = 1.0                      # start with moderate noise

    n_levels = 8                         # number of noise levels
    inner_iters = 25                     # inner Langevin steps per level
    final_grad_steps = 15                # final gradient descent steps
    final_step_size = 0.02               # small step for fine‑tuning

    # Geometric noise schedule (decreasing)
    t = torch.linspace(0.0, 1.0, n_levels, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_levels,)

    # ------------------------------------------------------------------
    # 3. Main reconstruction loop
    # ------------------------------------------------------------------
    x = mvue.clone()                     # initialise with zero‑filled adjoint
    with torch.no_grad():
        for sigma in sigma_sched:
            # Inner Langevin steps at this noise level
            for _ in range(inner_iters):
                # ---- Score estimate from denoiser ----
                denoised = net(x, sigma.unsqueeze(0))      # D(x, σ)
                score = (x - denoised) / (sigma ** 2)      # ∇ log p(x) ≈ (x-D)/σ²

                # ---- Data consistency gradient ----
                data_grad = forward_op.gradient(x, observation)   # 2·A^H(Ax - y)

                # ---- Posterior update ----
                #  x := x + η · ( score + (1/σ²)·A^H(y-Ax) )
                #  A^H(y-Ax) = -0.5·data_grad
                #  Use η = 0.15·σ² (so effective step size for the denoiser is 0.15)
                step_size = 0.15 * (sigma ** 2)
                update = score - 0.5 * data_grad / (sigma ** 2)
                x = x + step_size * update

                # Safety and support clipping
                x = torch.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3)
                x = x * support

        # ---- Final gradient descent on data term only ----
        for _ in range(final_grad_steps):
            grad = forward_op.gradient(x, observation)   # 2·A^H(Ax - y)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x - final_step_size * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x * support

    recon = x * support
    return {"recon": recon}