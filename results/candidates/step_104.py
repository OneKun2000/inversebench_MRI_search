import torch
import math

def solve(**kwargs):
    # Extract inputs
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    denoiser    = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Hyperparameters (tuned for speed / quality trade‑off)
    NUM_STEPS    = 55                     # number of diffusion steps
    SIGMA_MAX    = 80.0                   # initial noise level
    SIGMA_MIN    = max(denoiser.sigma_min, 0.02)  # final noise level
    GUIDE_START  = 0.6                    # guidance weight at high sigma
    GUIDE_END    = 0.08                   # guidance weight at low sigma
    REFINE_STEPS = 12                     # final data‑consistency gradient steps
    REFINE_LR    = 0.0008                 # step size for refinement (small)
    CLIP_VAL     = 20.0                   # value clipping bound
    # ------------------------------------------------------------------

    # Log‑spaced decreasing sigma schedule
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=NUM_STEPS + 1,
        device=device
    )

    # Initialisation: zero‑filled adjoint + high‑level noise
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    # ==================================================================
    # Main diffusion posterior sampling with data‑consistency guidance
    # ==================================================================
    for t in range(NUM_STEPS):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t + 1]
        # Linearly decreasing guidance weight
        guidance_weight = GUIDE_START + (GUIDE_END - GUIDE_START) * (t / (NUM_STEPS - 1))

        sigma_tensor = sigma_curr.unsqueeze(0)   # shape (1,) for denoiser

        with torch.no_grad():
            # 1) Denoise current estimate
            x0_hat = denoiser(x, sigma_tensor)

            # 2) Data‑consistency gradient at the denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

            # 3) DDIM‑style reverse step + guidance
            alpha = (sigma_next ** 2) / (sigma_curr ** 2)
            dsigma2 = sigma_curr ** 2 - sigma_next ** 2
            x = alpha * x + (1.0 - alpha) * x0_hat - guidance_weight * dsigma2 * g_data

            # Mild clipping to prevent extreme outliers
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ==================================================================
    # Final refinement: small‑step gradient descent on data term only
    # (improves data consistency without harming the prior quality)
    # ==================================================================
    for _ in range(REFINE_STEPS):
        g_data = forward_op.gradient(x, observation)
        x = x - REFINE_LR * g_data
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    return {'recon': x}