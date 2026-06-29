import torch
import math

def solve(**kwargs):
    # ── Extract inputs ──────────────────────────────────────────────────────
    obs         = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda')

    # Coil sensitivity support mask (region where maps are non-zero)
    maps    = forward_op.maps                          # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ── Parameters ──────────────────────────────────────────────────────────
    lam0       = 0.1                                   # base regularization
    n_sigma    = 20                                    # number of noise levels
    inner_it   = 2                                     # alternating steps per level
    cg_iters   = 10                                    # CG iterations per x‑update
    cg_iters_final = 15                                # CG for final refinement
    momentum   = 0.9                                   # momentum factor (FISTA-style)

    # ── Initialization: minimum‑norm least‑squares (CG without prior) ────
    def cg_least_squares(b, max_iters=10):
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
    x = cg_least_squares(mvue, max_iters=10)

    # ── Sigma schedule (geometric, decreasing) ──────────────────────────────
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 2.0                                    # start a bit higher for better initial denoising
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # ── Main alternating loop (HQS with adaptive beta) ────────────────────
    sigma_tensor = torch.as_tensor(1.0, device=device)
    prev_x = x.clone()                                 # for momentum

    for idx, sigma in enumerate(sigma_list):
        sigma_tensor.fill_(sigma)
        beta = lam0 / sigma                            # β = λ₀ / σ  → weaker prior at low σ

        # number of inner loops: reduce at low noise to save time
        cur_inner = inner_it if sigma > 0.1 else 1
        for _ in range(cur_inner):
            # Prior step: denoise current estimate
            with torch.no_grad():
                z = net(x, sigma_tensor)
            z = z * support

            # Data‑consistency step: solve (A^H A + β I) x = A^H y + β z
            rhs = mvue + beta * z
            # Warm‑start CG (use current x as initial guess)
            x0 = x.clone()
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

        # Momentum (accelerate convergence)
        if idx > 0:
            x_new = x + momentum * (x - prev_x)
            prev_x = x.clone()
            x = x_new
        else:
            prev_x = x.clone()

    # ── Final refinement (very low noise, more CG iterations) ──────────────
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam0 / sigma_min
    with torch.no_grad():
        z = net(x, sigma_final)
    z = z * support
    rhs = mvue + beta_final * z
    # CG with more iterations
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