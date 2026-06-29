import torch
import math

def solve(**kwargs):
    # Unpack inputs
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Hyperparameters (tuned for the given time budget)
    # ------------------------------------------------------------------
    # Stage 1: Diffusion posterior sampling
    NUM_DPS    = 50
    SIGMA_MAX  = 80.0
    SIGMA_MIN_DPS = max(net.sigma_min, 0.04)   # stay inside valid sigma range
    GUIDE_START = 0.9
    GUIDE_END   = 0.05

    # Stage 2: PnP‑HQS with TV
    NUM_PNP    = 10
    PNP_SIGMA_START = 0.5
    PNP_SIGMA_END   = net.sigma_min
    PNP_MU_FACTOR   = 2.0          # μ = MU_FACTOR / σ²
    PNP_INNER       = 2            # inner gradient steps per outer iteration
    TV_WEIGHT       = 5e-5

    # Stage 3: Final data‑consistency gradient steps
    FINAL_STEPS = 5
    FINAL_LR    = 0.001

    CLIP_VAL = 20.0                 # prevent extreme values

    # ------------------------------------------------------------------
    # Helper: total variation (TV) gradient (magnitude‑based, smoothed)
    # ------------------------------------------------------------------
    def tv_gradient(x):
        mag = torch.sqrt(x[:,0:1,:,:]**2 + x[:,1:2,:,:]**2 + 1e-8)
        dx = mag[:,:,1:,1:] - mag[:,:,:-1,1:]
        dy = mag[:,:,1:,1:] - mag[:,:,1:,:-1]
        dTV = torch.zeros_like(mag)
        dTV[:,:,1:,1:] = (dx/(dx.abs()+1e-8) + dy/(dy.abs()+1e-8))
        # chain rule to real/imaginary parts
        grad_real = dTV * (x[:,0:1] / (mag + 1e-8))
        grad_imag = dTV * (x[:,1:2] / (mag + 1e-8))
        return torch.cat([grad_real, grad_imag], dim=1)

    # ==================================================================
    # Stage 1 – Diffusion Posterior Sampling (DPS)
    # ==================================================================
    # log‑spaced noise levels (decreasing)
    sigmas_dps = torch.logspace(
        math.log10(SIGMA_MAX), math.log10(SIGMA_MIN_DPS),
        steps=NUM_DPS + 1, device=device
    )

    # initialise with zero‑filled adjoint + high‑level noise
    x = mvue + torch.randn_like(mvue) * SIGMA_MAX

    for t in range(NUM_DPS):
        sigma_t    = sigmas_dps[t]
        sigma_next = sigmas_dps[t + 1]

        # linearly decreasing guidance weight
        frac = t / max(NUM_DPS - 1, 1)
        guidance = GUIDE_START + (GUIDE_END - GUIDE_START) * frac

        # 1) Denoise current estimate
        with torch.no_grad():
            x0_hat = net(x, sigma_t.unsqueeze(0))

        # 2) Data‑consistency gradient at the denoised estimate
        g_data = forward_op.gradient(x0_hat, observation)

        # 3) DDIM‑style update with scaled guidance
        alpha   = (sigma_next / sigma_t) ** 2
        dsigma2 = sigma_t**2 - sigma_next**2
        x = (alpha * x
             + (1.0 - alpha) * x0_hat
             - guidance * dsigma2 * g_data / (sigma_t**2))
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ==================================================================
    # Stage 2 – Plug‑and‑Play Half‑Quadratic Splitting (HQS)
    # ==================================================================
    sigmas_pnp = torch.logspace(
        math.log10(PNP_SIGMA_START), math.log10(PNP_SIGMA_END),
        steps=NUM_PNP + 1, device=device
    )

    # initialise latent variable z by denoising the output of stage 1
    z = net(x, sigmas_pnp[0].unsqueeze(0))

    for i in range(NUM_PNP):
        sigma = sigmas_pnp[i]
        mu = PNP_MU_FACTOR / (sigma**2)          # data‑prior trade‑off

        # inner gradient descent loop (data consistency + proximity + TV)
        for _ in range(PNP_INNER):
            g_data = forward_op.gradient(x, observation)
            g_prox = 2.0 * mu * (x - z)
            g_tv   = TV_WEIGHT * tv_gradient(x)
            grad   = g_data + g_prox + g_tv

            # step size decreasing with sigma (small steps for low noise)
            lr = 0.0005 * (sigma / PNP_SIGMA_START)
            x = x - lr * grad
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

        # update latent variable by denoising the current image
        with torch.no_grad():
            z = net(x, sigma.unsqueeze(0))

    # ==================================================================
    # Stage 3 – Final data‑consistency refinement
    # ==================================================================
    for _ in range(FINAL_STEPS):
        g_data = forward_op.gradient(x, observation)
        x = x - FINAL_LR * g_data
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    return {'recon': x}