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
    # Hyperparameters
    # ------------------------------------------------------------------
    NUM_DIFF_STEPS   = 30                       # diffusion steps
    SIGMA_MAX        = 80.0
    SIGMA_MIN        = max(denoiser.sigma_min, 0.04)
    LAMBDA_GUIDE     = 0.3                      # scaling of diffusion guidance
    CG_ITERS         = 20                       # final data‑consistency CG steps
    CLIP_VAL         = 20.0
    # ------------------------------------------------------------------
    # Log‑spaced sigma schedule for diffusion
    # ------------------------------------------------------------------
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=NUM_DIFF_STEPS + 1,
        device=device
    )

    # Initialize with zero‑filled adjoint + high‑level noise
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    # ==================================================================
    # Diffusion posterior sampling (DPS‑style) with adaptive guidance
    # ==================================================================
    for t in range(NUM_DIFF_STEPS):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t + 1]
        dsigma2 = sigma_curr**2 - sigma_next**2

        sigma_tensor = sigma_curr.unsqueeze(0)

        with torch.no_grad():
            # Denoise current estimate
            x0_hat = denoiser(x, sigma_tensor)

            # Data‑consistency gradient at the denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

            # Normalise gradient to have roughly unit mean absolute value
            g_norm = g_data.abs().mean() + 1e-8
            g_scaled = LAMBDA_GUIDE * dsigma2 * g_data / g_norm

            # DDIM‑style reverse step with guidance
            alpha = (sigma_next**2) / (sigma_curr**2)
            x = alpha * x + (1.0 - alpha) * x0_hat - g_scaled

            # Mild clipping to prevent extreme outliers
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ==================================================================
    # Final data‑consistency projection via conjugate gradient
    # ==================================================================
    def cg_projection(x0, forward_op, observation, iters=CG_ITERS):
        """Solve min_x ||A(x) - observation||^2 using CG on normal equations."""
        # Initial residual r = y - A(x0)
        # We use the gradient to get -2*A^H r
        grad = forward_op.gradient(x0, observation)   # 2*A^H(A x0 - y)
        r = -grad / 2.0   # residual of normal equation: A^H(y - A x0)
        d = r.clone()
        x = x0.clone()
        for _ in range(iters):
            # Compute A(d)
            Ad = forward_op.forward(d)
            # Step length
            r_dot_r = (r * r).sum()
            Ad_dot_Ad = (Ad * Ad).sum()
            alpha = r_dot_r / (Ad_dot_Ad + 1e-12)
            # Update x
            x = x + alpha * d
            # New residual: r_new = r - alpha * A^H A d
            # Compute A^H A d via gradient of d with zero observation
            grad_d = forward_op.gradient(d, torch.zeros_like(observation))   # 2 A^H A d
            r_new = r - alpha * (grad_d / 2.0)
            # Conjugate direction update
            beta = (r_new * r_new).sum() / (r_dot_r + 1e-12)
            d = r_new + beta * d
            r = r_new
            # Optional clipping for stability
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)
        return x

    x = cg_projection(x, forward_op, observation, iters=CG_ITERS)

    return {'recon': x}