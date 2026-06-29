import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -------------------------------------------------------------------------
    # Unpack inputs
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # Coil support mask (region where sensitivity is non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        support_mask = support.expand(-1, 2, -1, -1).contiguous()  # (1,2,320,320)

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    max_outer = 30                    # number of outer ADMM iterations
    inner_steps = 7                   # gradient steps per outer data‑consistency update
    final_steps = 20                  # final pure data‑consistency refinement
    final_lr    = 0.005               # step for final refinement

    sigma_start = 30.0                # initial denoising level
    sigma_end   = net.sigma_min       # about 0.02
    # geometric schedule
    log_sigma = torch.linspace(
        float(torch.log(torch.tensor(sigma_start, device=device))),
        float(torch.log(torch.tensor(sigma_end, device=device))),
        max_outer, device=device
    )
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Initialisation
    # -------------------------------------------------------------------------
    x = mvue.clone()                  # primal variable
    v = mvue.clone()                  # auxiliary (denoised) variable
    u = torch.zeros_like(x)           # scaled dual variable

    # Clamp value to prevent explosion
    clip_val = 10.0

    def clamp_and_support(tensor):
        """Clamp values and apply support mask."""
        tensor.data = tensor.clamp(-clip_val, clip_val)
        tensor.data *= support_mask

    # -------------------------------------------------------------------------
    # ADMM main loop with scheduled sigma
    # -------------------------------------------------------------------------
    for i in range(max_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)

        # Compute penalty parameter based on current noise level
        rho = 1.0 / (sigma_i * sigma_i)          # μ = 1/σ²

        # Step size for inner gradient descent (data‑consistency subproblem)
        # Scaling chosen so that the update is stable over the whole rho range.
        step_size = 0.5 / (rho + 0.1)            # denominator avoids division by tiny ρ

        # -------------------------------------------------------------------------
        # 1) Data‑consistency subproblem: solve for x
        #    min_x  ||A x - y||² + ρ||x - (v - u)||²
        # -------------------------------------------------------------------------
        target = v - u                            # shifted auxiliary variable
        for _ in range(inner_steps):
            grad = forward_op.gradient(x, observation)   # ∇||A x - y||²
            grad = grad + rho * (x - target)
            x = x - step_size * grad
            # enforce constraints
            clamp_and_support(x)

        # -------------------------------------------------------------------------
        # 2) Denoising step (proximal mapping of the prior)
        # -------------------------------------------------------------------------
        with torch.no_grad():
            x_plus_u = x + u
            # The denoiser expects sigma inside [sigma_min, sigma_max]
            sigma_den = sigma_t.clamp(net.sigma_min, net.sigma_max)
            v = net(x_plus_u, sigma_den)
            clamp_and_support(v)

        # -------------------------------------------------------------------------
        # 3) Dual variable update
        # -------------------------------------------------------------------------
        u = u + (x - v)
        clamp_and_support(u)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (no prior)
    # -------------------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        clamp_and_support(x)

    # -------------------------------------------------------------------------
    # Return result
    # -------------------------------------------------------------------------
    return {"recon": x}