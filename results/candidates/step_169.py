import torch
import math

def solve(**kwargs):
    # Extract inputs
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    denoiser    = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ----------------------------------------------------------------
    # Hyperparameters (tuned for balance of speed and quality)
    # ----------------------------------------------------------------
    N_DIFFUSION     = 60                # number of diffusion steps
    SIGMA_MAX       = 100.0             # initial noise level
    SIGMA_MIN       = max(denoiser.sigma_min, 0.03)   # final noise level
    ETA_MIN         = 0.25              # guidance weight at high sigma
    ETA_MAX         = 1.0               # guidance weight at low sigma
    N_REFINE        = 12                # final refinement steps
    REFINE_SIGMA0   = 0.05              # initial denoiser sigma for refinement
    REFINE_SIGMA_END= max(denoiser.sigma_min, 0.02)
    REFINE_LR_START = 0.002             # learning rate for data‑consistency steps
    TV_WEIGHT       = 1e-5              # TV regularization weight (low)
    CLIP_VAL        = 20.0              # value clipping
    # ----------------------------------------------------------------

    # -----------------------------------------------------------------
    # Helper: TV gradient (magnitude‑based)
    # -----------------------------------------------------------------
    def tv_gradient(x):
        mag = torch.sqrt(x[:,0:1,:,:]**2 + x[:,1:2,:,:]**2 + 1e-8)
        dx = mag[:,:,1:,1:] - mag[:,:,:-1,1:]
        dy = mag[:,:,1:,1:] - mag[:,:,1:,:-1]
        dTV = torch.zeros_like(mag)
        dTV[:,:,1:,1:] = dx / (torch.abs(dx)+1e-8) + dy / (torch.abs(dy)+1e-8)
        d_real = dTV * (x[:,0:1,:,:] / (mag+1e-8))
        d_imag = dTV * (x[:,1:2,:,:] / (mag+1e-8))
        return torch.cat([d_real, d_imag], dim=1)

    # -----------------------------------------------------------------
    # Stage 1: Diffusion posterior sampling (DPS‑inspired)
    # -----------------------------------------------------------------
    # Log‑spaced sigma schedule (decreasing)
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX), math.log10(SIGMA_MIN), steps=N_DIFFUSION+1, device=device
    )

    # Initialise: mvue + high‑level noise (as in DPS)
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    # Guidance weights: linearly increasing from ETA_MIN to ETA_MAX
    eta_schedule = torch.linspace(ETA_MIN, ETA_MAX, steps=N_DIFFUSION, device=device)

    for t in range(N_DIFFUSION):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t+1]
        eta = eta_schedule[t]

        sigma_tensor = sigma_curr.unsqueeze(0)

        with torch.no_grad():
            # 1) Denoise current estimate -> x0_hat
            x0_hat = denoiser(x, sigma_tensor)

            # 2) Data‑consistency gradient at the denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

            # 3) DDIM‑style reverse step with data‑consistency guidance
            factor = sigma_next / sigma_curr
            x = (factor * x
                 + (1.0 - factor) * x0_hat
                 - eta * (sigma_curr - sigma_next) * g_data)

            # Mild clipping to prevent extreme outliers
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # -----------------------------------------------------------------
    # Stage 2: Refinement – alternate denoising and data‑consistency steps
    # -----------------------------------------------------------------
    sigma_refine = torch.as_tensor(REFINE_SIGMA0, device=device)
    sigma_tensor_ref = sigma_refine.unsqueeze(0)

    for i in range(N_REFINE):
        # a) Denoise current estimate
        with torch.no_grad():
            x = denoiser(x, sigma_tensor_ref)

        # b) Data‑consistency gradient (with small TV regularisation)
        g_data = forward_op.gradient(x, observation)
        g_tv = TV_WEIGHT * tv_gradient(x)
        grad = g_data + g_tv

        # Step size decays as sigma decreases
        lr = REFINE_LR_START * (sigma_refine / REFINE_SIGMA0)
        x = x - lr * grad
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

        # Update noise level for next iteration
        sigma_refine = max(sigma_refine * 0.85, REFINE_SIGMA_END)
        sigma_tensor_ref = sigma_refine.unsqueeze(0)

    # -----------------------------------------------------------------
    # Return final reconstruction
    # -----------------------------------------------------------------
    return {'recon': x}