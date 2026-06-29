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
    # =============== STAGE 1: Half Quadratic Splitting (HQS) ===============
    # Parameters for HQS
    hqs_num_steps = 40
    sigma_start   = 80.0
    sigma_end     = max(denoiser.sigma_min, 0.03)   # avoid sigma_min exactly
    cg_max_iters  = 15
    cg_tol        = 1e-5

    # Log‑spaced sigma schedule (descending)
    hqs_sigmas = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        steps=hqs_num_steps,
        device=device
    )

    # Pre‑compute A^H y (constant)
    with torch.no_grad():
        zero_img = torch.zeros_like(mvue)
        grad0 = forward_op.gradient(zero_img, observation)   # = -2 A^H y
        Ah_y = -0.5 * grad0                                  # = A^H y

    # Helper: apply (A^H A + mu I) to an image, returns a tensor same shape
    def T(x, mu):
        with torch.no_grad():
            grad = forward_op.gradient(x, torch.zeros_like(observation))
            return 0.5 * grad + mu * x

    # Conjugate gradient solver for (A^H A + mu I) x = b
    def cg_solve(b, x0, mu):
        x = x0.clone()
        r = b - T(x, mu)
        p = r.clone()
        rsq = torch.sum(r ** 2)
        rsq_init = rsq
        for _ in range(cg_max_iters):
            Ap = T(p, mu)
            alpha = rsq / (torch.sum(p * Ap) + 1e-8)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r ** 2)
            if rsq_new < cg_tol * rsq_init:
                break
            beta = rsq_new / (rsq + 1e-8)
            p = r + beta * p
            rsq = rsq_new
        return x

    # Initialize HQS
    z = mvue.clone()   # denoised auxiliary variable
    x = mvue.clone()   # data‑consistent variable (warm‑start)

    for sigma in hqs_sigmas:
        mu = 1.0 / (sigma ** 2)          # penalty parameter
        # Solve for x: (A^H A + mu I) x = A^H y + mu * z
        b = Ah_y + mu * z
        x = cg_solve(b, x0=x, mu=mu)

        # Denoising step (proximal operator of the prior)
        with torch.no_grad():
            z = denoiser(x, sigma)

    # At this point x is the final HQS reconstruction
    # (we keep x as the data‑consistent variable; z is the denoised version)
    # =============== END STAGE 1 ===============

    # =============== STAGE 2: Regularization by Denoising (RED) refinement ===============
    # Parameters for RED
    red_num_steps      = 50
    red_sigma_start    = 1.0
    red_sigma_end      = max(denoiser.sigma_min, 0.02)   # go as low as possible
    red_lr             = 0.05      # learning rate (gradient step size)
    red_inner_iters    = 2         # gradient steps per sigma level
    weight_data        = 1.0
    weight_prior       = 1.0

    # Log‑spaced sigma schedule (descending)
    red_sigmas = torch.logspace(
        math.log10(red_sigma_start),
        math.log10(red_sigma_end),
        steps=red_num_steps,
        device=device
    )

    # Initialize with the output of stage 1 (data‑consistent x)
    x = x.clone().detach()

    for sigma in red_sigmas:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        for _ in range(red_inner_iters):
            with torch.no_grad():
                # Data consistency gradient
                g_data = forward_op.gradient(x, observation)

                # Prior gradient from denoiser (RED)
                den = denoiser(x, sigma_tensor)
                g_prior = (x - den) / (sigma ** 2)

                # Combine gradients (no normalisation; step size is small)
                combined = weight_data * g_data + weight_prior * g_prior
                x = x - red_lr * combined

                # Mild clipping to avoid extreme outliers
                x = torch.clamp(x, -10.0, 10.0)

    # =============== END STAGE 2 ===============
    return {'recon': x}