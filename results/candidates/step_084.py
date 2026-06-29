import torch
import math

def solve(**kwargs):
    # Extract inputs
    observation = kwargs['observation']          # (1,2,320,320) on device
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Hyperparameters
    N_STEPS     = 50                             # number of diffusion steps
    SIGMA_MAX   = 80.0                           # start noise level
    SIGMA_MIN   = max(denoiser.sigma_min, 0.02)  # final noise level
    LAMBDA_GUIDE = 0.1                           # guidance strength
    LR_FINAL    = 0.01                           # final refinement step size
    FINAL_ITERS = 10                             # number of final gradient steps
    CLIP        = 10.0                           # value clipping
    # ------------------------------------------------------------------

    # Sigmoid schedule (log‑spaced decreasing)
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS,
        device=device
    )

    # Initialisation: start from mvue + high noise
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    # ------------------------------------------------------------------
    # Diffusion posterior sampling with data‑consistency guidance
    for t in range(N_STEPS - 1):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t + 1]
        sigma_curr_t = sigma_curr.unsqueeze(0)   # shape (1,) for denoiser

        with torch.no_grad():
            # Denoise: get MMSE estimate of clean image
            x0_hat = denoiser(x, sigma_curr_t)

            # Data‑consistency gradient at the denoised estimate
            g = forward_op.gradient(x0_hat, observation)   # ∇_x0 ||A(x0)-y||^2

            # Deterministic reverse step (DDIM+guidance)
            alpha = (sigma_next ** 2) / (sigma_curr ** 2)
            step = (sigma_curr ** 2 - sigma_next ** 2) * g
            x = alpha * x + (1 - alpha) * x0_hat - LAMBDA_GUIDE * step

            # Clamp to avoid extreme values
            x = torch.clamp(x, -CLIP, CLIP)

    # ------------------------------------------------------------------
    # Final refinement: a few small‑step data‑consistency gradient updates
    for _ in range(FINAL_ITERS):
        g = forward_op.gradient(x, observation)
        x = x - LR_FINAL * g
        x = torch.clamp(x, -CLIP, CLIP)

    return {'recon': x}