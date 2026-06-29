import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using an ensemble of
    half‑quadratic splitting (HQS) algorithms with random initialisations.
    The final reconstruction is the pixel‑wise average of the individual
    reconstructions, followed by a light data‑consistency refinement.
    """
    # ── Extract inputs ──────────────────────────────────────────────────────
    obs        = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue       = kwargs['mvue']
    net        = kwargs['net']
    device     = kwargs.get('device', 'cuda')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps    = forward_op.maps                           # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ── Parameters ──────────────────────────────────────────────────────────
    lam          = 0.1                                 # regularisation strength
    sigma_min    = max(net.sigma_min, 0.02)            # minimum allowed sigma
    sigma_max    = 0.8                                 # start sigma (empirically good)
    n_sigma      = 10                                  # number of noise levels
    sigma_list   = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    inner_iters  = 4                                   # alternating steps per level
    cg_iters     = 8                                   # CG iterations per x‑update
    n_ensemble   = 5                                   # number of independent runs
    initial_noise_std = 0.02                           # std of added Gaussian noise

    # ── Helper: conjugate gradient for (A^H A + β I) x = b ────────────────
    def cg_solve(b, x0, beta, max_iters=cg_iters):
        x = x0.clone()
        # residual = b - (A^H A x + β x)
        r = b - (forward_op.gradient(x, obs) + mvue + beta * x)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 1e-12:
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

    # ── Ensemble reconstruction ─────────────────────────────────────────────
    recon_accum = torch.zeros_like(mvue)
    sigma_tensor = torch.as_tensor(1.0, device=device)   # reusable scalar

    for _ in range(n_ensemble):
        # Random initialisation: slightly perturb the zero‑filled adjoint
        x = mvue + torch.randn_like(mvue) * initial_noise_std

        # Main HQS loop over decreasing noise levels
        for sigma in sigma_list:
            sigma_tensor.fill_(sigma)
            beta = lam / (sigma * sigma)

            for _ in range(inner_iters):
                # ── Prior step (denoising) ──
                with torch.no_grad():
                    z = net(x, sigma_tensor)
                z = z * support

                # ── Data‑consistency step (CG) ──
                rhs = mvue + beta * z
                x = cg_solve(rhs, x0=z, beta=beta, max_iters=cg_iters)

        # Final refinement at sigma_min
        sigma_ref = torch.as_tensor(sigma_min, device=device)
        beta_ref  = lam / (sigma_ref * sigma_ref)
        with torch.no_grad():
            z = net(x, sigma_ref)
        z = z * support
        rhs = mvue + beta_ref * z
        x = cg_solve(rhs, x0=z, beta=beta_ref, max_iters=cg_iters + 2)
        x = x * support

        recon_accum += x

    # Average over the ensemble
    recon = recon_accum / n_ensemble

    # ── Final data‑consistency pass on the averaged image ─────────────────
    # Solve (A^H A + β_final I) x = A^H y + β_final * recon with small β_final
    beta_final = 0.01
    rhs_final = mvue + beta_final * recon
    recon = cg_solve(rhs_final, x0=recon, beta=beta_final, max_iters=10)
    recon = recon * support

    return {'recon': recon}