import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser and a preconditioned conjugate gradient (PCG)
    solver for the data‑consistency sub‑problem.  The preconditioner is built from the
    coil‑sensitivity maps, accelerating convergence and allowing more iterations
    within the time budget.  A carefully tuned noise‑level schedule and multiple
    inner loops per level yield improved reconstruction quality.
    """
    # ── Extract inputs ──────────────────────────────────────────────────────
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ── Coil‑sensitivity support mask ──────────────────────────────────────
    maps = forward_op.maps                                # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ── Preconditioner: diagonal of A^H A (approximate) ────────────────────
    #   For each pixel, diag = sum_c |S_c|^2  (FFT is orthonormal)
    diag_ATA = (maps.abs().pow(2).sum(dim=1, keepdim=True)).to(device)  # (1,1,320,320)
    # Avoid division by zero
    diag_ATA = torch.clamp(diag_ATA, min=1e-12)

    # ── Parameters ──────────────────────────────────────────────────────────
    lam = 0.05                                 # regularisation strength
    n_sigma = 20                               # number of noise levels
    inner_iters = 4                            # HQS inner loops per sigma level
    cg_iters = 8                               # PCG iterations per x update
    final_cg_iters = 15                        # extra iterations at the end

    # Sigma schedule: geometric from sigma_max down to sigma_min
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_min),
        math.log10(sigma_max),
        n_sigma,
        device=device
    ).flip(0)                                   # decreasing order

    # ── Preconditioned CG solver ───────────────────────────────────────────
    def pcg_solve(rhs, x0, beta, max_iters=10, tol=1e-6):
        """
        Solve (A^H A + β I) x = rhs using PCG with preconditioner M = 1/(d+β).
        rhs = mvue + β*z   (shape (1,2,320,320)).
        """
        x = x0.clone()
        # Compute initial residual: r = rhs - (A^H A x + β x)
        # A^H A x = grad(x) + mvue
        grad_x = forward_op.gradient(x, obs)
        r = rhs - (grad_x + mvue + beta * x)

        # Preconditioner: M = 1 / (diag_ATA + β)
        M = 1.0 / (diag_ATA + beta)

        z = M * r
        p = z.clone()
        r_dot_z = torch.dot(r.flatten(), z.flatten())

        for _ in range(max_iters):
            # Compute A^H A p  = grad(p) + mvue
            grad_p = forward_op.gradient(p, obs)
            Ap = grad_p + mvue + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = r_dot_z / pAp
            x = x + alpha * p
            r = r - alpha * Ap

            # Compute new preconditioned direction
            z_new = M * r
            r_dot_z_new = torch.dot(r.flatten(), z_new.flatten())
            if r_dot_z_new < tol:
                break
            beta_cg = r_dot_z_new / r_dot_z
            p = z_new + beta_cg * p
            r_dot_z = r_dot_z_new

        return x

    # ── Initialise with the zero‑filled adjoint image ──────────────────────
    x = mvue.clone().to(device)

    # ── Main HQS loop over decreasing noise levels ─────────────────────────
    for sigma in sigma_list:
        beta = lam / (sigma * sigma)                 # β = λ / σ²
        for _ in range(inner_iters):
            # Denoising step (prior)
            with torch.no_grad():
                z = net(x, sigma)
            z = z * support                          # enforce support

            # Data‑consistency step (PCG)
            rhs = mvue + beta * z
            x = pcg_solve(rhs, x0=z, beta=beta, max_iters=cg_iters)

        # Project onto support after each sigma level
        x = x * support

    # ── Final refinement at sigma_min ──────────────────────────────────────
    sigma_ref = sigma_min
    beta_ref = lam / (sigma_ref * sigma_ref)
    with torch.no_grad():
        z_ref = net(x, sigma_ref)
    z_ref = z_ref * support
    rhs_ref = mvue + beta_ref * z_ref
    x = pcg_solve(rhs_ref, x0=z_ref, beta=beta_ref, max_iters=final_cg_iters)
    x = x * support

    return {'recon': x}