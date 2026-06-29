import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using half-quadratic splitting (HQS)
    with a pretrained diffusion denoiser. The data-consistency sub-problem is solved
    via conjugate gradient (CG). A constant regularization weight (beta) is kept
    across noise levels, and multiple denoising+CG cycles are performed per sigma
    to improve convergence.
    """
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps                          # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0                                 # typical aliasing level of mvue
    n_sigma = 15                                    # number of decreasing noise levels
    beta = 0.5                                      # constant regularization weight
    inner_cycles = 2                                # denoising+CG per sigma level
    cg_iters = 10                                   # CG iterations for x update

    # Geometric sigma schedule from high to low
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # Initialise with the zero-filled adjoint image
    x = mvue.clone().to(device)

    # ------------------------------------------------------------------
    # Conjugate gradient solver for (A^H A + β I) x = mvue + β z
    # ------------------------------------------------------------------
    def cg_solve(z, x0):
        rhs = mvue + beta * z
        # Initial residual: r = rhs - (A^H A + βI) x0
        # (A^H A + βI) x0 = (A^H A x0 - A^H y) + mvue + β x0 = grad(x0) + mvue + β x0
        grad_x0 = forward_op.gradient(x0, obs)
        Ax0 = grad_x0 + mvue + beta * x0
        r = rhs - Ax0
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        x = x0.clone()
        for _ in range(cg_iters):
            # Ap = (A^H A + βI) p
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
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

    # ------------------------------------------------------------------
    # Main HQS loop over decreasing noise levels
    # ------------------------------------------------------------------
    for sigma in sigma_list:
        sigma_tensor = sigma.expand(1).to(device)   # shape (1,) for network

        for _ in range(inner_cycles):
            # Denoising step (prior)
            with torch.no_grad():
                z = net(x, sigma_tensor)
            z = z * support

            # Data-consistency step (CG)
            x = cg_solve(z, x0=x)
            x = x * support

    # ------------------------------------------------------------------
    # Final refinement: one more data-consistency step with small beta
    # ------------------------------------------------------------------
    beta_final = 0.01
    # No denoising – simply regularised least-squares to clean residual aliasing
    # rhs = mvue (since no prior term)
    # CG solver for (A^H A + β_final I) x = mvue
    rhs_final = mvue.clone()
    grad_x = forward_op.gradient(x, obs)
    r = rhs_final - (grad_x + mvue + beta_final * x)
    p = r.clone()
    rdot = torch.dot(r.flatten(), r.flatten())
    for _ in range(10):   # a few extra CG steps
        Ap = forward_op.gradient(p, obs) + mvue + beta_final * p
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
    x = x * support

    return {'recon': x}