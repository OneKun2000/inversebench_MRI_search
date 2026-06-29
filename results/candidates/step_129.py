import torch
import math

def solve(**kwargs):
    # Extract inputs
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Hyperparameters
    NUM_DIFF   = 80                     # diffusion steps
    SIGMA_MAX  = 80.0
    SIGMA_MIN  = max(net.sigma_min, 0.02)
    GUIDE_INIT = 0.12                   # guidance strength at highest sigma
    GUIDE_FIN  = 0.01                   # guidance strength at lowest sigma
    CG_ITERS   = 20                     # conjugate gradient refinement
    CG_MU      = 0.1                    # data-prior trade-off in CG
    CLIP_VAL   = 20.0

    ##################################################################
    # 1. Diffusion posterior sampling (DPS inspired)
    ##################################################################
    # log-spaced decreasing sigma schedule
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX), math.log10(SIGMA_MIN), steps=NUM_DIFF, device=device
    )

    # Initialize: zero-filled adjoint + high-level noise
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    for i in range(NUM_DIFF - 1):
        sigma_curr = sigmas[i]
        sigma_next = sigmas[i+1]

        with torch.no_grad():
            # Denoised estimate
            x0_hat = net(x, sigma_curr.unsqueeze(0))

            # Data consistency gradient at the denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

        # Deterministic reverse ODE step (EDM probability flow)
        x = x + (sigma_next - sigma_curr) / sigma_curr * (x - x0_hat)

        # Guidance weight: linearly decreasing
        gamma_t = GUIDE_INIT + (GUIDE_FIN - GUIDE_INIT) * (i / (NUM_DIFF - 2))
        x = x - gamma_t * (sigma_curr**2 - sigma_next**2) * g_data

        # Clipping to prevent extreme outliers
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    ##################################################################
    # 2. Conjugate Gradient refinement for data consistency
    ##################################################################
    # Precompute the right-hand side of the regularized normal equation:
    # (A^H A + mu I) x = A^H y + mu * z   with z = current x
    z = x.detach().clone()
    rhs = mvue + CG_MU * z

    # Helper: compute A^H A(x) = 0.5 * gradient(x, 0)
    def AHA(x_in):
        return 0.5 * forward_op.gradient(x_in, torch.zeros_like(observation))

    # CG solver
    x_cg = x.detach().clone().requires_grad_(False)
    r = rhs - (AHA(x_cg) + CG_MU * x_cg)
    p = r.clone()
    rsq = torch.sum(r * r)

    for _ in range(CG_ITERS):
        Ap = AHA(p) + CG_MU * p
        alpha = rsq / torch.sum(p * Ap)
        x_cg = x_cg + alpha * p
        r_new = r - alpha * Ap
        rsq_new = torch.sum(r_new * r_new)
        if rsq_new < 1e-12:
            break
        p = r_new + (rsq_new / rsq) * p
        r = r_new
        rsq = rsq_new

    ##################################################################
    # 3. Optional final denoising to remove any residual noise
    ##################################################################
    with torch.no_grad():
        x_final = net(x_cg, sigmas[-1].unsqueeze(0))

    return {'recon': x_final}