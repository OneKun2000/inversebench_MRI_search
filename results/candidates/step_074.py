import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using half-quadratic splitting (HQS)
    with a pretrained diffusion denoiser.  The data-consistency subproblem is
    solved with conjugate gradient (CG).  The implementation uses the correct
    gradient-based formulation, a finely‑sampled sigma schedule, and a final
    refinement loop to maximise dynamic‑range PSNR.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Hyperparameters (derived from successful baseline)
    # ------------------------------------------------------------------
    beta_factor = 0.1          # scaling of the prior weight (lambda in HQS)
    n_sigma = 20               # number of noise levels
    n_cg = 10                  # CG iterations per data‑consistency step
    n_refine = 3               # additional refinement loops at the smallest sigma
    n_cg_refine = 15           # CG iterations during refinement

    # Geometric sigma schedule from 0.5 down to net.sigma_min
    sigma_min = net.sigma_min
    sigma_list = torch.logspace(
        math.log10(0.5), math.log10(sigma_min), n_sigma, device=device
    )[0]                     # already decreasing? logspace is increasing; we flip
    sigma_list = sigma_list.flip(0)   # decreasing order

    # ------------------------------------------------------------------
    # Initialise with the zero‑filled adjoint image
    # ------------------------------------------------------------------
    x = mvue.clone().to(device)

    # ------------------------------------------------------------------
    # Conjugate gradient solver for (grad + beta I) x = beta * z
    # ------------------------------------------------------------------
    def cg_solve(z, x_init, beta, max_iter=n_cg):
        u = x_init.clone()
        # residual = beta*z - (grad(u) + beta*u)
        r = beta * z - (forward_op.gradient(u, obs) + beta * u)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = forward_op.gradient(p, obs) + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 1e-8:
                break
            alpha = rdot / pAp
            u = u + alpha * p
            r_new = r - alpha * Ap
            rdot_new = torch.dot(r_new.flatten(), r_new.flatten())
            if rdot_new < 1e-6:
                r = r_new
                break
            beta_cg = rdot_new / rdot
            p = r_new + beta_cg * p
            r = r_new
            rdot = rdot_new
        return u

    # ------------------------------------------------------------------
    # Main HQS loop over decreasing noise levels
    # ------------------------------------------------------------------
    for sigma in sigma_list:
        beta = beta_factor / (sigma * sigma)   # prior weight for this noise level

        # Denoising step (diffusion prior)
        with torch.no_grad():
            z = net(x, sigma)
        z = z * support                     # restrict to coil support

        # Data‑consistency step (CG)
        x = cg_solve(z, x, beta, max_iter=n_cg)

    # ------------------------------------------------------------------
    # Final refinement at the smallest noise level (stronger data fit)
    # ------------------------------------------------------------------
    sigma_final = torch.as_tensor(sigma_min, device=device)
    for _ in range(n_refine):
        beta_final = beta_factor / (sigma_final * sigma_final)
        with torch.no_grad():
            z = net(x, sigma_final)
        z = z * support
        x = cg_solve(z, x, beta_final, max_iter=n_cg_refine)

    # ------------------------------------------------------------------
    # Ensure support (outside coil sensitivity region should be zero)
    # ------------------------------------------------------------------
    x = x * support

    return {'recon': x}