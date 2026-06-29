import torch

def solve(**kwargs):
    # --------------------------------------------------------------
    # 1. Extract inputs and auxiliary quantities
    # --------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask
    maps = forward_op.maps                           # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()               # binary support
    support_2ch = support.expand(-1, 2, -1, -1)      # (1, 2, 320, 320)

    # --------------------------------------------------------------
    # 2. Diffusion schedule (EDM geometric schedule)
    # --------------------------------------------------------------
    sigma_min = net.sigma_min          # ≈ 0.02
    sigma_max = 20.0                   # can be smaller than net.sigma_max to save steps
    N = 60                             # number of reverse steps

    # geometric schedule: sigma_i = sigma_max * (sigma_min/sigma_max)^(i/(N-1))
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # --------------------------------------------------------------
    # 3. Initialize from the zero‑filled adjoint
    # --------------------------------------------------------------
    x = mvue.clone() * support_2ch

    # --------------------------------------------------------------
    # 4. Deterministic reverse diffusion with data‑consistency correction
    # --------------------------------------------------------------
    with torch.no_grad():
        for i in range(N-1, 0, -1):
            sigma = sigma_sched[i].unsqueeze(0)      # (1,) shape for net
            sigma_val = sigma.item()

            # ---- Denoising step ----
            x0_pred = net(x, sigma)                  # (1, 2, 320, 320)
            x0_pred = torch.nan_to_num(x0_pred, nan=0.0, posinf=100.0, neginf=-100.0)

            # ---- Data consistency correction on x0_pred (two gradient steps) ----
            step_size = 0.01
            for _ in range(2):
                grad = forward_op.gradient(x0_pred, observation)
                grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
                x0_pred = x0_pred - step_size * grad
                x0_pred = x0_pred * support_2ch

            # ---- Deterministic reverse step (DDIM / EDM ODE) ----
            eps = (x - x0_pred) / sigma_val          # estimated noise
            sigma_next = sigma_sched[i-1].item()
            x = x0_pred + sigma_next * eps
            x = x * support_2ch

    # --------------------------------------------------------------
    # 5. Final data‑consistency refinement (gradient descent)
    # --------------------------------------------------------------
    refine_steps = 30
    refine_lr = 0.05
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - refine_lr * grad
        x = x * support_2ch

    return {"recon": x}