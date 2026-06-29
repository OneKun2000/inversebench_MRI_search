import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Hyperparameters
    N_STEPS          = 100                       # number of diffusion steps
    SIGMA_MAX        = 80.0                      # starting noise level
    SIGMA_MIN        = max(denoiser.sigma_min, 0.02)  # final noise level
    CORRECTION_STEPS = 2                         # gradient corrections per sigma
    LAMBDA_CORR      = 0.001                     # base step size for correction (normalised)
    FINAL_ITERS      = 50                        # final data‑consistency updates
    FINAL_LR         = 0.0005                    # step size for final refinement
    CLIP             = 10.0                      # value clipping threshold
    # ------------------------------------------------------------------
    # Log‑spaced sigma schedule (decreasing)
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialisation: zero‑filled adjoint + high noise to start reverse process
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX
    # ------------------------------------------------------------------
    # Main diffusion loop with data‑consistency correction at each noise level
    for i in range(N_STEPS - 1):
        sigma_curr = sigmas[i]
        sigma_next = sigmas[i+1]
        sigma_t = torch.as_tensor(sigma_curr, device=device)

        with torch.no_grad():
            # 1) Denoise current image
            x0_hat = denoiser(x, sigma_t)        # MMSE estimate of clean image

            # 2) Apply several gradient correction steps on the clean estimate
            for _ in range(CORRECTION_STEPS):
                g = forward_op.gradient(x0_hat, observation)  # grad of ||A(x0_hat)-y||^2
                g_norm = g.norm() + 1e-8
                # Normalised gradient update (step size small relative to image scale)
                x0_hat = x0_hat - LAMBDA_CORR * (g / g_norm)
                x0_hat = torch.clamp(x0_hat, -CLIP, CLIP)

            # 3) Compute next noisy image (DDPM forward step)
            noise = torch.randn_like(x)
            x = x0_hat + sigma_next * noise
            x = torch.clamp(x, -CLIP, CLIP)
    # ------------------------------------------------------------------
    # Final refinement: small‑step gradient descent on data term only
    for _ in range(FINAL_ITERS):
        g = forward_op.gradient(x, observation)
        g_norm = g.norm() + 1e-8
        x = x - FINAL_LR * (g / g_norm)
        x = torch.clamp(x, -CLIP, CLIP)
    # ------------------------------------------------------------------
    return {'recon': x}