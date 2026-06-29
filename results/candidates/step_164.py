import torch
import math

def solve(**kwargs):
    # extract arguments
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # support mask (region where coil sensitivities are non-zero)
    maps = forward_op.maps                       # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # parameters
    # ------------------------------------------------------------------
    lam = 0.3                              # regularization strength
    n_sigma = 10                           # number of decreasing noise levels
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)                              # descending order

    inner_iters = 2                        # ADMM iterations per sigma level
    cg_iters = 6                           # conjugate gradient iterations per x‑update

    # ------------------------------------------------------------------
    # CG solver for (A^H A + β I) x = rhs
    # ------------------------------------------------------------------
    def cg_solve(rhs, beta, x0, max_iters=cg_iters):
        x = x0.clone()
        # residual: r = rhs - (A^H A x + β x)
        Ax = forward_op.gradient(x, obs) + mvue   # A^H A x
        r = rhs - Ax - beta * x
        p = r.clone()
        rsold = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
            alpha = rsold / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew < 1e-6:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # fast data‑only CG initialization (few steps to reduce aliasing)
    # ------------------------------------------------------------------
    def data_cg(x0, max_iters=5):
        x = x0.clone()
        # residual r = mvue - A^H A x = -grad(x,obs)
        r = -forward_op.gradient(x, obs)
        p = r.clone()
        rsold = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + mvue   # A^H A p
            alpha = rsold / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew < 1e-6:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x

    # initial guess: a few CG steps on the data term only
    x = data_cg(mvue, max_iters=5)
    z = x.clone()
    u = torch.zeros_like(x)                # ADMM dual variable

    # ------------------------------------------------------------------
    # main ADMM loop over decreasing noise levels
    # ------------------------------------------------------------------
    for sigma in sigma_list:
        beta = lam / (sigma * sigma)        # penalty parameter for x‑update
        for _ in range(inner_iters):
            # x‑update: solve (A^H A + β I) x = A^H y + β (z - u)
            rhs = mvue + beta * (z - u)
            x = cg_solve(rhs, beta, x)

            # z‑update: denoising (plug‑and‑play prior)
            with torch.no_grad():
                z = net(x + u, sigma)
            z = z * support

            # u‑update: dual variable
            u = u + (x - z)

    # ------------------------------------------------------------------
    # final refinement with smallest sigma
    # ------------------------------------------------------------------
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_final * sigma_final)
    for _ in range(2):
        rhs = mvue + beta_final * (z - u)
        x = cg_solve(rhs, beta_final, x)
        with torch.no_grad():
            z = net(x + u, sigma_final)
        z = z * support
        u = u + (x - z)

    # enforce support and return
    x = x * support
    return {'recon': x}