import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Hyperparameters (tuned for 120 s time budget)
    # ------------------------------------------------------------------
    # Stage 1: Diffusion posterior sampling
    N1              = 40                         # number of steps
    SIGMA_MAX       = 80.0
    SIGMA_MIN1      = max(denoiser.sigma_min, 0.05)
    # Stage 2: PnP‑HQS refinement
    N2              = 40                         # number of refinement iterations
    SIGMA_START2    = 0.5
    SIGMA_END2      = max(denoiser.sigma_min, 0.02)
    INNER_ITERS     = 3                          # gradient steps per iteration
    BASE_LR         = 0.0008                     # learning rate for gradient descent
    MU_FACTOR       = 2.0                        # mu = MU_FACTOR / sigma^2
    TV_WEIGHT       = 1e-4                       # total variation regularization weight
    CLIP_VAL        = 20.0                       # value clipping
    # ------------------------------------------------------------------
    # Helper: total variation gradient (magnitude‑based)
    # ------------------------------------------------------------------
    def tv_gradient(x):
        # x: (1,2,320,320)
        mag = torch.sqrt(x[:,0:1,:,:]**2 + x[:,1:2,:,:]**2 + 1e-8)  # (1,1,320,320)
        # finite differences
        dx = mag[:,:,1:,1:] - mag[:,:,:-1,1:]   # horizontal diff
        dy = mag[:,:,1:,1:] - mag[:,:,1:,:-1]   # vertical diff
        # gradient of TV w.r.t magnitude
        dTV_dmag = torch.zeros_like(mag)
        dTV_dmag[:,:,1:,1:] = (dx / (torch.abs(dx) + 1e-8) + dy / (torch.abs(dy) + 1e-8))
        # chain rule to real/imag
        d_real = dTV_dmag * (x[:,0:1,:,:] / (mag + 1e-8))
        d_imag = dTV_dmag * (x[:,1:2,:,:] / (mag + 1e-8))
        return torch.cat([d_real, d_imag], dim=1)

    # ------------------------------------------------------------------
    # Stage 1: Diffusion posterior sampling (DPS‑inspired)
    # ------------------------------------------------------------------
    sigmas1 = torch.logspace(
        math.log10(SIGMA_MAX), math.log10(SIGMA_MIN1), steps=N1, device=device
    )

    # Initialize with mvue + high noise
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    for t in range(N1 - 1):
        sigma_curr = sigmas1[t]
        sigma_next = sigmas1[t + 1]

        sigma_tensor = sigma_curr.unsqueeze(0)   # shape (1,) for denoiser

        with torch.no_grad():
            # Denoise
            x0_hat = denoiser(x, sigma_tensor)

            # Data consistency gradient at denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

            # DDIM reverse step with scaled guidance (DPS‑style)
            alpha = (sigma_next ** 2) / (sigma_curr ** 2)
            dsigma2 = sigma_curr ** 2 - sigma_next ** 2
            # guidance weight: 1.0, gradient divided by sigma_curr^2
            x = alpha * x + (1.0 - alpha) * x0_hat - dsigma2 * g_data / (sigma_curr ** 2)

            # Clamp to avoid extreme values
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Stage 2: Plug‑and‑Play Half‑Quadratic Splitting (PnP‑HQS)
    # ------------------------------------------------------------------
    sigmas2 = torch.logspace(
        math.log10(SIGMA_START2), math.log10(SIGMA_END2), steps=N2, device=device
    )

    # We keep the last x from Stage 1 as initialization
    z = denoiser(x, sigmas2[0].unsqueeze(0))    # warm start for z

    for i in range(N2):
        sigma = sigmas2[i]
        mu = MU_FACTOR / (sigma ** 2)           # data‑prior trade‑off

        # Inner gradient descent steps for data consistency + proximity to z
        for _ in range(INNER_ITERS):
            # Data consistency gradient
            g_data = forward_op.gradient(x, observation)
            # Proximity gradient
            g_prox = 2.0 * mu * (x - z)
            # TV gradient (optional)
            g_tv = TV_WEIGHT * tv_gradient(x)
            # Total gradient
            grad = g_data + g_prox + g_tv

            # Step size: decrease as sigma decreases (larger noise -> smaller steps)
            lr = BASE_LR * (sigma / SIGMA_START2)
            x = x - lr * grad
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

        # Update prior estimate by denoising
        with torch.no_grad():
            z = denoiser(x, sigma.unsqueeze(0))

    # ------------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------------
    return {'recon': x}