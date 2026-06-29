import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser.  The data‑consistency sub‑problem is solved
    with conjugate gradient (CG) using the correct operator scaling.  A refined
    noise‑level schedule and a moderate number of alternating steps balance
    reconstruction quality and computational cost.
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
    maps = forward_op.maps                           # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    lam = 0.10                     # regularization strength
    sigma_min = max(net.sigma_min, 0.02)  # 0.02
    sigma_max = 1.0                # typical aliasing level of mvue
    n_sigma = 10                   # number of noise levels
    inner_iters = 3                # alternating steps per sigma
    cg_iters = 8                   # CG iterations per x update

    # Geometric schedule from sigma_max down to sigma_min
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # Initialise with the zero‑filled adjoint image
    x = mvue.clone().to(device)

    # ------------------------------------------------------------------
    # CG solver for the data‑consistency sub‑problem
    #   Solve  (A^H A + β I) x = A^H y + β z
    # ------------------------------------------------------------------
    def cg_solve(z, beta):
        rhs = mvue + beta * z                # right‑hand side
        x0 = z.clone()
        # Residual initialisation
        # compute A^H A x0
        grad_x0 = forward_op.gradient(x0, obs)   # 2*(A^H A x0 - A^H y)
        AtA_x0 = (grad_x0 + 2.0 * mvue) / 2.0   # A^H A x0
        r = rhs - (AtA_x0 + beta * x0)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        x = x0.clone()

        for _ in range(cg_iters):
            # Apply (A^H A + β I) to p
            grad_p = forward_op.gradient(p, obs)   # 2*(A^H A p - A^H y)
            AtA_p = (grad_p + 2.0 * mvue) / 2.0   # A^H A p
            Ap = AtA_p + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0.0:
                break
            alpha = rdot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rdot_new = torch.dot(r.flatten(), r.flatten())
            if rdot_new < 1e-8:
                break
            beta_cg = rdot_new / rdot
            p = r + beta_cg * p
            rdot = rdot_new
        return x

    # ------------------------------------------------------------------
    # Main HQS loop over decreasing noise levels
    # ------------------------------------------------------------------
    sigma_tensor = torch.zeros(1, device=device)   # placeholder
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        beta = lam / (sigma * sigma)               # β = λ / σ²

        for _ in range(inner_iters):
            # ---- z update: denoise (diffusion prior) ----
            with torch.no_grad():
                z = net(x, sigma_tensor)
            z = z * support                        # enforce support

            # ---- x update: solve (A^H A + β I) x = mvue + β z ----
            x = cg_solve(z, beta)

    # ------------------------------------------------------------------
    # Final refinement with the smallest noise level
    # ------------------------------------------------------------------
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_final * sigma_final)
    with torch.no_grad():
        z = net(x, sigma_final)
    z = z * support
    x = cg_solve(z, beta_final)

    # Apply support mask one final time
    x = x * support

    return {'recon': x}