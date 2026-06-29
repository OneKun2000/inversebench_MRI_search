import torch
import math

def solve(**kwargs):
    """
    Improved multi‑coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a dense noise schedule and fine‑tuned parameters.
    """
    # ── Extract inputs ──────────────────────────────────────────────────────────
    obs         = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda')

    # Coil sensitivity support mask
    maps    = forward_op.maps                              # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ── Parameters ──────────────────────────────────────────────────────────────
    lam          = 0.05                                    # regularisation strength
    n_sigma      = 50                                      # number of noise levels
    cg_iters     = 15                                      # CG per x‑update
    cg_iters_init = 15                                     # CG for initialisation
    cg_iters_final = 30                                    # CG for final refinement

    # ── Initialisation: least‑squares solution ──────────────────────────────────
    def cg_least_squares(b, max_iters):
        x = torch.zeros_like(b)
        r = b - (forward_op.gradient(x, obs) + mvue)   # A^H A x - A^H y
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + mvue
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 1e-12:
                break
            alpha = rdot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rdot_new = torch.dot(r.flatten(), r.flatten())
            if rdot_new < 1e-8:
                break
            beta = rdot_new / rdot
            p = r + beta * p
            rdot = rdot_new
        return x

    x = cg_least_squares(mvue, max_iters=cg_iters_init)

    # ── Sigma schedule (geometric, decreasing) ──────────────────────────────────
    sigma_max = 0.8
    sigma_min = net.sigma_min
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # ── Helper: CG for (A^H A + β I) x = b ──────────────────────────────────────
    def cg_solve(beta, rhs, x0):
        x = x0.clone()
        r = rhs - (forward_op.gradient(x, obs) + mvue + beta * x)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        for _ in range(cg_iters):
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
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

    # ── Main HQS loop ───────────────────────────────────────────────────────────
    sigma_tensor = torch.as_tensor(1.0, device=device)
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)

        # Denoising step (diffusion prior)
        with torch.no_grad():
            z = net(x, sigma_tensor)
        z = z * support                                     # enforce support

        # Data‑consistency step
        beta = lam / (sigma * sigma)
        rhs = mvue + beta * z
        x = cg_solve(beta, rhs, x0=x)                      # warm‑start from current x

    # ── Final refinement ────────────────────────────────────────────────────────
    sigma_ref = torch.as_tensor(sigma_min, device=device)
    with torch.no_grad():
        z = net(x, sigma_ref)
    z = z * support
    beta_final = lam / (sigma_min * sigma_min)
    rhs = mvue + beta_final * z
    # Use more CG iterations for the final solve
    # Re‑implement CG with increased iters locally
    x_final = x.clone()
    r = rhs - (forward_op.gradient(x_final, obs) + mvue + beta_final * x_final)
    p = r.clone()
    rdot = torch.dot(r.flatten(), r.flatten())
    for _ in range(cg_iters_final):
        Ap = forward_op.gradient(p, obs) + mvue + beta_final * p
        pAp = torch.dot(p.flatten(), Ap.flatten())
        if pAp <= 0:
            break
        alpha = rdot / pAp
        x_final = x_final + alpha * p
        r = r - alpha * Ap
        rdot_new = torch.dot(r.flatten(), r.flatten())
        if rdot_new < 1e-8:
            break
        beta_cg = rdot_new / rdot
        p = r + beta_cg * p
        rdot = rdot_new
    x = x_final

    # Apply support mask
    x = x * support

    return {'recon': x}