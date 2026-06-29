import torch

def solve(**kwargs):
    # -----------------------------------------------------------------
    # 1. Extract inputs and auxiliary quantities
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()         # binary support
    support_2ch = support.expand(-1, 2, -1, -1) # (1, 2, 320, 320)

    # -----------------------------------------------------------------
    # 2. Diffusion guidance parameters
    # -----------------------------------------------------------------
    sigma_max = net.sigma_max          # ~100
    sigma_min = net.sigma_min          # ~0.02
    n_steps = 50                       # number of reverse diffusion steps
    gamma = 0.5                        # data‑consistency step factor (scaled by sigma²)
    refine_steps = 20                  # final data‑consistency gradient steps
    refine_lr = 0.05                   # learning rate for final refinement

    # Geometric sigma schedule (n_steps+1 points)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** torch.linspace(0., 1., n_steps + 1, device=device)

    # -----------------------------------------------------------------
    # 3. Initialise with pure noise (on support)
    # -----------------------------------------------------------------
    x = torch.randn(1, 2, 320, 320, device=device) * sigma_sched[0]
    x = x * support_2ch

    # -----------------------------------------------------------------
    # 4. Reverse diffusion with measurement guidance (deterministic ODE)
    # -----------------------------------------------------------------
    with torch.no_grad():
        for i in range(n_steps):
            sigma = sigma_sched[i]
            sigma_next = sigma_sched[i + 1]

            # --- Denoising step (prior) ---
            x0 = net(x, sigma.expand(1).to(device))
            x0 = torch.nan_to_num(x0, nan=0.0)

            # --- Data‑consistency gradient on the denoised estimate ---
            grad_data = forward_op.gradient(x0, observation)
            grad_data = torch.nan_to_num(grad_data, nan=0.0, posinf=1e3, neginf=-1e3)

            # --- Modify the clean estimate towards data fidelity ---
            step_size = gamma * (sigma.item() ** 2)
            x0_dc = x0 - step_size * grad_data
            x0_dc = x0_dc * support_2ch

            # --- ODE step (probability flow) ---
            delta_sigma = sigma_next - sigma   # negative
            if sigma > 0:
                x = x + delta_sigma * (x - x0_dc) / sigma
            else:
                x = x0_dc
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # -----------------------------------------------------------------
    # 5. Final data‑consistency refinement (pure gradient descent)
    # -----------------------------------------------------------------
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - refine_lr * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    return {"recon": x}