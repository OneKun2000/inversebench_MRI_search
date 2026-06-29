import torch
import math

def solve(**kwargs):
    # Extract inputs
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    denoiser    = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ----------------------------------------------------------------------
    # Hyperparameters (tuned for 120 s time budget, ~70 denoiser calls)
    # ----------------------------------------------------------------------
    # Stage 1: Diffusion posterior sampling
    N1             = 50                       # number of steps
    SIGMA_MAX      = 80.0
    SIGMA_MIN1     = max(denoiser.sigma_min, 0.05)
    GUIDE_START    = 0.3                      # guidance weight at high sigma
    GUIDE_END      = 0.05                     # guidance weight at low sigma

    # Stage 2: RED refinement
    N2             = 20                       # number of outer RED rounds
    INNER_RED      = 3                        # gradient steps per round
    SIGMA_RED_START = 0.3
    SIGMA_RED_END  = max(denoiser.sigma_min, 0.02)
    LAMBDA_RED     = 0.15                      # RED regulariser weight
    TV_WEIGHT      = 5e-5                     # TV regulariser weight
    LR_RED         = 0.001                    # learning rate for RED

    # Final refinement
    REFINE_STEPS   = 10
    REFINE_LR      = 0.001

    CLIP           = 20.0                     # value clipping
    # ----------------------------------------------------------------------

    def tv_gradient(x):
        """Gradient of isotropic TV (magnitude‑based) w.r.t. real/imag."""
        mag = torch.sqrt(x[:,0:1]**2 + x[:,1:2]**2 + 1e-8)  # (1,1,320,320)
        # horizontal and vertical differences
        dx = mag[:,:,1:,1:] - mag[:,:,:-1,1:]
        dy = mag[:,:,1:,1:] - mag[:,:,1:,:-1]
        # gradient of TV w.r.t. magnitude
        dTV = torch.zeros_like(mag)
        # edge-crop to match magnitude shape
        dTV[:,:,1:,1:] = (dx / (dx.abs() + 1e-8) + dy / (dy.abs() + 1e-8))
        # chain rule to real/imag
        grad_real = dTV * (x[:,0:1] / (mag + 1e-8))
        grad_imag = dTV * (x[:,1:2] / (mag + 1e-8))
        return torch.cat([grad_real, grad_imag], dim=1)

    # ----------------------------------------------------------------------
    # Stage 1: Diffusion posterior sampling (DPS)
    # ----------------------------------------------------------------------
    # Log‑spaced sigma schedule (decreasing)
    sigmas1 = torch.logspace(
        math.log10(SIGMA_MAX), math.log10(SIGMA_MIN1), steps=N1+1, device=device
    )

    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    for t in range(N1):
        sigma_curr = sigmas1[t]
        sigma_next = sigmas1[t+1]
        guidance_weight = GUIDE_START + (GUIDE_END - GUIDE_START) * (t / (N1 - 1))

        # Denoise current estimate
        with torch.no_grad():
            D = denoiser(x, sigma_curr.unsqueeze(0))

        # Data‑consistency gradient at the clean estimate
        g_data = forward_op.gradient(D, observation)

        # DDIM‑style unconditional step (deterministic)
        # x_next = D + (sigma_next / sigma_curr) * (x - D)
        x_unc = D + (sigma_next / sigma_curr) * (x - D)

        # Guidance: subtract scaled gradient
        # The factor (sigma_curr^2 - sigma_next^2) matches the variance reduction
        x = x_unc - guidance_weight * (sigma_curr**2 - sigma_next**2) * g_data
        x = torch.clamp(x, -CLIP, CLIP)

    # ----------------------------------------------------------------------
    # Stage 2: RED refinement (Regularisation by Denoising)
    # ----------------------------------------------------------------------
    sigmas2 = torch.logspace(
        math.log10(SIGMA_RED_START), math.log10(SIGMA_RED_END), steps=N2, device=device
    )

    for sigma in sigmas2:
        for _ in range(INNER_RED):
            with torch.no_grad():
                D = denoiser(x, sigma.unsqueeze(0))

            g_data = forward_op.gradient(x, observation)
            g_prior = x - D                      # RED gradient (approximate)
            g_tv = TV_WEIGHT * tv_gradient(x)
            total_grad = g_data + LAMBDA_RED * g_prior + g_tv

            x = x - LR_RED * total_grad
            x = torch.clamp(x, -CLIP, CLIP)

    # ----------------------------------------------------------------------
    # Final data‑only gradient descent
    # ----------------------------------------------------------------------
    for _ in range(REFINE_STEPS):
        g_data = forward_op.gradient(x, observation)
        x = x - REFINE_LR * g_data
        x = torch.clamp(x, -CLIP, CLIP)

    return {'recon': x}