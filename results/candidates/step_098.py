import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser.  The data‑consistency sub‑problem is solved
    with a conjugate gradient (CG) solver.  A sigma‑dependent regularisation weight
    (β = λ/σ) is used to avoid over‑regularisation at fine scales, and a fine
    geometric sigma schedule with multiple inner denoising steps is employed.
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
    # Hyperparameters
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    lam = 0.03                                      # base regularisation strength
    n_sigma = 20                                    # number of sigma steps
    inner_iters = 3                                 # alternating steps per sigma
    cg_iters = 10                                   # CG iterations per x update

    # Sigma schedule: geometric from sigma_max down to sigma_min
    sigma_min = max(net.sigma_min, 0.02)            # ensure valid sigma
    sigma_max = 0.9                                 # start from moderate aliasing
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)                                       # decreasing order

    # Initialise with the zero‑filled adjoint image
    x = mvue.clone().to(device)

    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # Conjugate gradient solver for (A^H A + β I) x = mvue + β z
    # Uses warm start from previous iterate.
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    def cg_solve(z, beta, x_init):
        rhs = mvue + beta * z
        x = x_init.clone()
        r = rhs - (forward_op.gradient(x, obs) + beta * x + mvue)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        for _ in range(cg_iters):
            Ap = forward_op.gradient(p, obs) + beta * p + mvue
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:                # safeguard against non‑positive curvature
                break
            alpha = rdot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rdot_new = torch.dot(r.flatten(), r.flatten())
            if rdot_new < 1e-6:         # early stop if residual is small
                break
            beta_cg = rdot_new / rdot
            p = r + beta_cg * p
            rdot = rdot_new
        return x

    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # Main HQS loop over decreasing noise levels
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    for sigma in sigma_list:
        beta = lam / sigma               # β = λ/σ  (instead of λ/σ²)
        for _ in range(inner_iters):
            # Denoising step (prior)
            with torch.no_grad():
                z = net(x, sigma)
            z = z * support              # enforce coil sensitivity support

            # Data‑consistency step (CG) with warm start
            x = cg_solve(z, beta, x)

    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # Final refinement with sigma_min (data consistency only, then one denoising)
    # –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    sigma_ref = torch.as_tensor(sigma_min, device=device)
    beta_ref = lam / sigma_ref
    with torch.no_grad():
        z = net(x, sigma_ref)
    z = z * support
    x = cg_solve(z, beta_ref, x)         # warm start from current x
    x = x * support

    return {'recon': x}