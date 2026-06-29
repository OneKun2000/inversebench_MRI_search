import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser.  The data‑consistency sub‑problem is solved
    with a conjugate gradient (CG) solver.  A carefully chosen noise‑level schedule
    and a single denoising update per sigma level are used to balance performance
    and computational cost.
    """
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps = forward_op.maps                          # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # Parameters
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    lam = 0.05                                      # fixed regularisation strength
    n_sigma = 12                                    # number of sigma steps
    cg_iters = 5                                    # CG iterations per x update

    # Sigma schedule: geometric from 1.0 down to sigma_min (0.02)
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0                                 # typical aliasing level of mvue
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)                                       # decreasing order

    # Initialise with the zero‑filled adjoint image
    x = mvue.clone().to(device)

    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # CG solver for the data‑consistency sub‑problem
    #   Solve  (A^H A + β I) x = A^H y + β z
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    def cg_solve(z, beta):
        rhs = mvue + beta * z                       # right‑hand side
        x0 = z.clone()
        r = rhs - (forward_op.gradient(x0, obs) + beta * x0 + mvue)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        x = x0
        for _ in range(cg_iters):
            # Apply (A^H A + β I) to p
            Ap = forward_op.gradient(p, obs) + beta * p + mvue
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = rdot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rdot_new = torch.dot(r.flatten(), r.flatten())
            if rdot_new < 1e-6:
                break
            beta_cg = rdot_new / rdot
            p = r + beta_cg * p
            rdot = rdot_new
        return x

    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # Main HQS loop over decreasing noise levels
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    for sigma in sigma_list:
        beta = lam / (sigma * sigma)                # β = λ / σ²
        # Denoising step (prior)
        with torch.no_grad():
            z = net(x, sigma)
        z = z * support                             # enforce support
        # Data‑consistency step (CG)
        x = cg_solve(z, beta)

    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # Final refinement with very small sigma (only one step)
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    sigma_ref = torch.as_tensor(sigma_min, device=device)
    beta_ref = lam / (sigma_ref * sigma_ref)
    with torch.no_grad():
        z = net(x, sigma_ref)
    z = z * support
    x = cg_solve(z, beta_ref)

    # Ensure support (outside the coil sensitivity region should be zero)
    x = x * support

    return {'recon': x}