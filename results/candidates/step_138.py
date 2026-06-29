import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    observation = kwargs['observation']          # (1,2,320,320) complex-valued as real/imag
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320) zero-filled adjoint
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Hyperparameters (tuned for 120 s budget)
    # ------------------------------------------------------------------
    # Stage 1: DPS (diffusion posterior sampling)
    NUM_DPS_STEPS   = 30
    SIGMA_MAX       = 80.0
    SIGMA_MIN_DPS   = max(denoiser.sigma_min, 0.05)

    # Stage 2: RED (regularization by denoising) refinement
    NUM_RED_OUTER   = 40          # number of sigma levels
    INNER_STEPS     = 5           # gradient steps per sigma level
    SIGMA_START_RED = 0.5
    SIGMA_END_RED   = max(denoiser.sigma_min, 0.02)
    LAMBDA_FACTOR   = 2.0         # lambda = LAMBDA_FACTOR / sigma^2
    LR_RED          = 0.002       # base learning rate for RED gradient steps

    # Stage 3: Final data-consistency polishing
    FINAL_STEPS     = 10
    FINAL_LR        = 0.001

    CLIP_VAL        = 20.0        # value clipping to avoid outliers

    # ------------------------------------------------------------------
    # Helper: total variation gradient (magnitude-based)
    # ------------------------------------------------------------------
    def tv_gradient(x, weight=1e-4):
        mag = torch.sqrt(x[:,0:1,:,:]**2 + x[:,1:2,:,:]**2 + 1e-8)
        dx = mag[:,:,1:,1:] - mag[:,:,:-1,1:]   # horizontal diff
        dy = mag[:,:,1:,1:] - mag[:,:,1:,:-1]   # vertical diff
        dTV_dmag = torch.zeros_like(mag)
        dTV_dmag[:,:,1:,1:] = (dx / (dx.abs() + 1e-8) + dy / (dy.abs() + 1e-8))
        d_real = weight * dTV_dmag * (x[:,0:1,:,:] / (mag + 1e-8))
        d_imag = weight * dTV_dmag * (x[:,1:2,:,:] / (mag + 1e-8))
        return torch.cat([d_real, d_imag], dim=1)

    # ------------------------------------------------------------------
    # Stage 1: DPS (posterior sampling with diffusion)
    # ------------------------------------------------------------------
    sigmas_dps = torch.logspace(
        math.log10(SIGMA_MAX), math.log10(SIGMA_MIN_DPS), steps=NUM_DPS_STEPS + 1,
        device=device
    )

    # Initialize with zero-filled + high noise
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    for t in range(NUM_DPS_STEPS):
        sigma_curr = sigmas_dps[t]
        sigma_next = sigmas_dps[t+1]

        sigma_tensor = sigma_curr.unsqueeze(0)   # shape (1,) for denoiser

        with torch.no_grad():
            # 1) Denoise to get x0_hat
            x0_hat = denoiser(x, sigma_tensor)

            # 2) Data-consistency gradient at x0_hat
            grad_data = forward_op.gradient(x0_hat, observation)

            # 3) DPS update (Chung et al., scaled gradient)
            alpha = (sigma_next ** 2) / (sigma_curr ** 2)
            dsigma2 = sigma_curr ** 2 - sigma_next ** 2
            # guidance weight = 1, gradient divided by sigma_curr^2 as in DPS
            x = alpha * x + (1.0 - alpha) * x0_hat - dsigma2 * grad_data / (sigma_curr ** 2)

            # Clamping to avoid divergence
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Stage 2: RED (Regularization by Denoising) refinement
    # ------------------------------------------------------------------
    sigmas_red = torch.logspace(
        math.log10(SIGMA_START_RED), math.log10(SIGMA_END_RED),
        steps=NUM_RED_OUTER, device=device
    )

    # Use the DPS result as starting point
    for i in range(NUM_RED_OUTER):
        sigma = sigmas_red[i]
        sigma_tensor = sigma.unsqueeze(0)

        # RED regularisation strength
        lam = LAMBDA_FACTOR / (sigma ** 2)

        # Inner gradient descent steps
        for _ in range(INNER_STEPS):
            # Data-consistency gradient
            grad_data = forward_op.gradient(x, observation)

            # RED gradient: lambda * (x - denoiser(x, sigma))
            with torch.no_grad():
                den = denoiser(x, sigma_tensor)
            grad_red = lam * (x - den)

            # Optional TV gradient (small)
            grad_tv = tv_gradient(x, weight=1e-4)

            # Total gradient (normalize data gradient to similar scale)
            # We manually scale by the RMS of grad_data to keep steps stable
            rms = grad_data.norm() / math.sqrt(grad_data.numel())
            if rms > 1e-8:
                grad_data_scaled = grad_data / rms * 0.1
            else:
                grad_data_scaled = grad_data

            grad = grad_data_scaled + grad_red + grad_tv

            # Update: learning rate decreases with sigma
            lr = LR_RED * (sigma / SIGMA_START_RED)
            x = x - lr * grad
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Stage 3: Final data-consistency polishing (no denoiser)
    # ------------------------------------------------------------------
    for _ in range(FINAL_STEPS):
        grad_data = forward_op.gradient(x, observation)
        # Normalize gradient to avoid overshoot
        rms = grad_data.norm() / math.sqrt(grad_data.numel())
        if rms > 1e-8:
            grad_data = grad_data / rms * 0.1
        x = x - FINAL_LR * grad_data
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    return {'recon': x}