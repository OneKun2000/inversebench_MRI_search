import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a simplified
    Diffusion Posterior Sampling (DPS) algorithm with the pretrained
    EDM denoiser as the score approximator.

    The approach:
    - Start from the zero‑filled adjoint image plus Gaussian noise at σ_max.
    - Run T=50 reverse‑diffusion steps from σ_max down to σ_min.
    - At each step, combine the score (via the denoiser) with the
      likelihood gradient to guide the reconstruction toward data
      consistency.
    - After the diffusion chain, apply a short gradient‑descent
      refinement on the data‑consistency objective.
    - The likelihood weight  ζ and the noise schedule are tuned to
      balance prior and measurements.

    This method directly leverages the diffusion prior in a principled
    posterior‑sampling framework, which we expect to outperform the
    earlier plug‑and‑play HQS schemes.
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask
    maps = forward_op.maps                               # (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                    # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)               # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. DPS hyper‑parameters
    # ------------------------------------------------------------------
    T = 50                        # number of reverse steps
    sigma_max = 50.0              # initial noise level
    sigma_min = net.sigma_min     # ≈ 0.02
    zeta = 0.5                    # likelihood weight (tuned)

    # Geometric schedule
    step = torch.linspace(0.0, 1.0, T + 1, device=device)
    sigmas = sigma_max * (sigma_min / sigma_max) ** step   # shape (T+1,)
    # sigmas[0]=sigma_max, sigmas[T]=sigma_min

    # ------------------------------------------------------------------
    # 3. Initialise at σ_max (start from mvue plus noise)
    # ------------------------------------------------------------------
    noise = torch.randn_like(mvue) * sigma_max
    x = mvue + noise
    x = x * support

    # ------------------------------------------------------------------
    # 4. Reverse diffusion with measurement guidance
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(T):
            sigma_cur = sigmas[i]      # current σ
            sigma_next = sigmas[i+1]   # next σ (smaller)

            # ---- Score via denoiser ----
            # The denoiser expects sigma as a 1‑D tensor
            sigma_t = sigma_cur.unsqueeze(0)   # shape (1,)
            den = net(x, sigma_t)              # D(x, σ)
            den = torch.nan_to_num(den, nan=0.0, posinf=100.0, neginf=-100.0)
            score = (den - x) / (sigma_cur ** 2)

            # ---- Likelihood gradient (from forward operator) ----
            # forward_op.gradient returns 2·Aᴴ(Ax - y)
            grad_data = forward_op.gradient(x, observation)   # (1,2,320,320)
            # Aᴴ(y - Ax) = - grad_data / 2
            ll_grad = -0.5 * grad_data
            ll_grad = torch.nan_to_num(ll_grad, nan=0.0, posinf=1e4, neginf=-1e4)

            # ---- Update step ----
            dt = sigma_cur ** 2 - sigma_next ** 2
            x = x + dt * (score + zeta * ll_grad)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support

    # ------------------------------------------------------------------
    # 5. Final data‑consistency refinement (gradient descent)
    # ------------------------------------------------------------------
    with torch.no_grad():
        step_size = 0.1
        for _ in range(20):
            grad = forward_op.gradient(x, observation)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
            x = x - step_size * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support

    recon = x * support
    return {"recon": recon}