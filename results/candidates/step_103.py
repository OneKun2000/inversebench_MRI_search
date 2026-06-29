import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    observation = kwargs['observation']          # (1,2,320,320) on device
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Hyperparameters
    SIGMA_MAX   = 80.0                           # start noise level
    SIGMA_MIN   = max(denoiser.sigma_min, 0.02)  # final noise level (≥0.02)
    N_STEPS     = 60                             # number of ODE steps (Heun → 2× denoiser calls)
    LAMBDA_GUIDE = 0.2                           # guidance strength
    FINAL_LR    = 0.01                           # step size for final data-consistency refinement
    FINAL_ITERS = 15                             # number of final gradient steps
    CLIP        = 10.0                           # value clipping
    # ------------------------------------------------------------------
    # Create log-spaced sigma schedule (decreasing)
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialisation: start from pure noise scaled by sigma_max
    x = torch.randn_like(mvue) * SIGMA_MAX
    # ------------------------------------------------------------------
    # Deterministic reverse diffusion with data‑consistency guidance (Heun's method)
    for t in range(N_STEPS - 1):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t + 1]
        delta_sigma = sigma_next - sigma_curr   # negative

        # Current drift
        sigma_curr_t = torch.as_tensor(sigma_curr, device=device)
        with torch.no_grad():
            denoised_curr = denoiser(x, sigma_curr_t)          # D(x, sigma_curr)
        g_curr = forward_op.gradient(denoised_curr, observation)
        drift_curr = (x - denoised_curr) / sigma_curr - LAMBDA_GUIDE * g_curr

        # Euler step (predictor)
        x_temp = x + delta_sigma * drift_curr
        x_temp = torch.clamp(x_temp, -CLIP, CLIP)

        # Compute drift at the predictor point
        sigma_next_t = torch.as_tensor(sigma_next, device=device)
        with torch.no_grad():
            denoised_next = denoiser(x_temp, sigma_next_t)
        g_next = forward_op.gradient(denoised_next, observation)
        drift_next = (x_temp - denoised_next) / sigma_next - LAMBDA_GUIDE * g_next

        # Heun corrector
        x = x + 0.5 * delta_sigma * (drift_curr + drift_next)
        x = torch.clamp(x, -CLIP, CLIP)
    # ------------------------------------------------------------------
    # Final data‑consistency refinement (small steps, no denoiser)
    for _ in range(FINAL_ITERS):
        g = forward_op.gradient(x, observation)
        x = x - FINAL_LR * g
        x = torch.clamp(x, -CLIP, CLIP)
    # ------------------------------------------------------------------
    return {'recon': x}