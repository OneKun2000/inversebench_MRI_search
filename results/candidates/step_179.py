import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser.  Improved initialisation, more inner
    iterations, and a carefully tuned schedule lead to higher reconstruction quality.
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
    lam        = 0.1                                      # regularisation strength
    n_sigma    = 15                                       # number of noise levels
    inner_it   = 4                                        # alternating steps per level
    cg_iters   = 10                                       # CG iterations per x‑update
    cg_iters_final = 20                                   # CG for the final refinement

    # ── Better initialisation: minimum‑norm least‑squares (CG without prior) ──
    x0 = torch.zeros_like(mvue)
    def cg_initial(b, max_iters=10):
        x = torch.zeros_like(b)
        r = b - (forward_op.gradient(x, obs) + mvue)   # A^H A x + 0*I - A^H y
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
    x = cg_initial(mvue, max_iters=10)                    # least‑squares solution

    # ── Sigma schedule (geometric, decreasing) ──────────────────────────────
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # ── Main HQS loop ─────────────────────────────────────────────────────────
    sigma_tensor = torch.as_tensor(1.0, device=device)   # reusable scalar
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        beta = lam / (sigma * sigma)                     # β = λ / σ²

        for _ in range(inner_it):
            # Prior step: denoise current estimate
            with torch.no_grad():
                z = net(x, sigma_tensor)
            z = z * support                              # enforce support

            # Data‑consistency step: solve (A^H A + β I) x = A^H y + β z
            rhs = mvue + beta * z
            # CG solver
            x0 = z.clone()
            r = rhs - (forward_op.gradient(x0, obs) + mvue + beta * x0)
            p = r.clone()
            rdot = torch.dot(r.flatten(), r.flatten())
            x_cg = x0
            for _ in range(cg_iters):
                Ap = forward_op.gradient(p, obs) + mvue + beta * p
                pAp = torch.dot(p.flatten(), Ap.flatten())
                if pAp <= 0:
                    break
                alpha = rdot / pAp
                x_cg = x_cg + alpha * p
                r = r - alpha * Ap
                rdot_new = torch.dot(r.flatten(), r.flatten())
                if rdot_new < 1e-8:
                    break
                beta_cg = rdot_new / rdot
                p = r + beta_cg * p
                rdot = rdot_new
            x = x_cg

    # ── Final refinement (very small sigma, more CG iterations) ────────────
    sigma_ref = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_ref * sigma_ref)
    with torch.no_grad():
        z = net(x, sigma_ref)
    z = z * support
    rhs = mvue + beta_final * z
    # Run CG with additional iterations
    x0 = z.clone()
    r = rhs - (forward_op.gradient(x0, obs) + mvue + beta_final * x0)
    p = r.clone()
    rdot = torch.dot(r.flatten(), r.flatten())
    x = x0
    for _ in range(cg_iters_final):
        Ap = forward_op.gradient(p, obs) + mvue + beta_final * p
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

    # Enforce coil sensitivity support
    x = x * support

    return {'recon': x}