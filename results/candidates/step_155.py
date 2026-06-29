import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract parameters and auxiliary quantities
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
    # 2. Diffusion ODE schedule and parameters
    # ------------------------------------------------------------------
    N = 30                         # number of ODE steps
    sigma_max = 80.0               # initial noise level ( ≤ net.sigma_max )
    sigma_min = max(0.03, net.sigma_min)   # final noise level
    # Geometric schedule from sigma_max down to sigma_min
    t = torch.linspace(0.0, 1.0, N + 1, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (N+1,)

    # Data consistency step size (diminishing as sigma decreases)
    dc_scale = 0.08                # base scale

    # ------------------------------------------------------------------
    # 3. Helper function for data consistency gradient with safety
    # ------------------------------------------------------------------
    def data_gradient(x):
        g = forward_op.gradient(x, observation)
        # Clamp to avoid extreme values
        return torch.nan_to_num(g, nan=0.0, posinf=1e3, neginf=-1e3)

    # ------------------------------------------------------------------
    # 4. Diffusion ODE solver with measurement guidance
    # ------------------------------------------------------------------
    # Initialize with pure Gaussian noise (unconditional start)
    x = torch.randn_like(mvue) * sigma_max

    with torch.no_grad():
        for i in range(N):
            sigma_cur = sigma_sched[i]
            sigma_nxt = sigma_sched[i + 1]
            delta_sigma = sigma_cur - sigma_nxt

            # --- ODE step (probability flow) ---
            # Denoise estimate at current sigma
            den = net(x, sigma_cur.expand(1).to(device))
            den = torch.nan_to_num(den, nan=0.0, posinf=100.0, neginf=-100.0)

            # EDM ODE: dx = (x - D(x;σ)) / σ  * dσ
            x = x - delta_sigma * (x - den) / sigma_cur

            # --- Data consistency correction ---
            # Scale the correction step according to sigma
            step = dc_scale * (sigma_cur / sigma_max)
            grad = data_gradient(x)
            # Normalize gradient to prevent huge updates
            grad_norm = grad.norm() + 1e-8
            x = x - step * (grad / grad_norm) * grad.norm().item()  # preserve direction but control magnitude
            # Alternative simpler: x = x - step * grad
            # For stability, use the normalized version
            x = x - step * grad / torch.max(grad_norm, torch.tensor(1.0, device=device))

            # Enforce support masking
            x = x * support_2ch
            # Clip to reasonable range (avoid overflow)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)

    # ------------------------------------------------------------------
    # 5. Final refinement with pure gradient descent
    # ------------------------------------------------------------------
    ref_steps = 15
    ref_lr = 0.05
    for _ in range(ref_steps):
        grad = data_gradient(x)
        x = x - ref_lr * grad
        x = x * support_2ch
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)

    return {"recon": x}