import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract arguments
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ------------------------------------------------------------------
    # Coil‑sensitivity support mask
    # ------------------------------------------------------------------
    maps = forward_op.maps                                 # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()                     # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)                # (1, 2, 320, 320)

    # Zero observation for computing AᴴA term
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    N_iter = 150                      # number of PnP iterations
    sigma_max = 10.0                  # starting noise level
    sigma_min = net.sigma_min         # ≈ 0.02
    step_size_final = 0.005           # for final data‑consistency refinement
    n_final = 20                      # number of final gradient steps

    # Geometric noise schedule
    t = torch.linspace(0.0, 1.0, N_iter, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (N_iter,)

    # ------------------------------------------------------------------
    # Main Plug‑and‑Play loop with explicit data consistency
    # ------------------------------------------------------------------
    x = mvue.clone()
    with torch.no_grad():
        for i in range(N_iter):
            sigma = sigma_sched[i]

            # 1. Denoising step (prior)
            z = net(x, sigma.unsqueeze(0))

            # 2. Approximate data‑consistency step
            #    x = z - AᴴA z + Aᴴy   =  z - 0.5 * gradient(z, 0) + mvue
            #    This is one gradient descent step on ||Ax - y||^2 + ||x - z||^2.
            x = z - 0.5 * forward_op.gradient(z, zero_obs) + mvue

            # 3. Apply support mask and clamp to avoid extreme values
            x = x * support
            x = torch.clamp(x, -5.0, 5.0)

        # 4. Final gradient descent on data fidelity only (no denoising)
        for _ in range(n_final):
            grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax - y)
            grad = torch.nan_to_num(grad, nan=0.0)
            x = x - step_size_final * grad
            x = x * support
            x = torch.clamp(x, -5.0, 5.0)

    recon = x * support
    return {"recon": recon}