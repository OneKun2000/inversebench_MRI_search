import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a diffusion denoiser prior
    with a half‑quadratic splitting (HQS) scheme augmented by additional inner
    denoising steps per iteration, and a final total‑variation (TV) refinement.
    The data‑consistency sub‑problem is solved with the conjugate gradient (CG)
    method.  The loop uses a geometric noise schedule and multiple prior updates
    per sigma level to better exploit the diffusion model.
    """
    # ── Extract arguments ──────────────────────────────────────────────────
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps = forward_op.maps                         # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ── Parameters ────────────────────────────────────────────────────────
    lam = 0.12                                     # data‑consistency weight
    n_sigma = 15                                   # number of noise levels
    inner_iters = 5                                # (denoise + CG) per sigma
    denoise_steps = 3                              # denoising calls per inner it
    cg_iters = 5                                   # CG steps per data‑consistency solve
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0                                # typical aliasing level of mvue

    # Geometric schedule of noise levels (decreasing)
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # ── Initialise ────────────────────────────────────────────────────────
    x = mvue.clone().to(device)                    # start from adjoint estimate

    # ── Helper: CG solver for (A^H A + β I) x = b ──────────────────────
    def cg_solve(b, x0, beta):
        x = x0.clone()
        r = b - (forward_op.gradient(x, obs) + mvue + beta * x)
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
            if rdot_new < 1e-6:
                break
            beta_cg = rdot_new / rdot
            p = r + beta_cg * p
            rdot = rdot_new
        return x

    # ── Main HQS loop with extra denoising steps ──────────────────────────
    for sigma in sigma_list:
        beta = lam / (sigma * sigma)               # β = λ / σ²
        sigma_tensor = torch.as_tensor(sigma, device=device)

        for _ in range(inner_iters):
            # (a) Repeated denoising to better leverage the prior
            for _ in range(denoise_steps):
                with torch.no_grad():
                    x = net(x, sigma_tensor)
                x = x * support                    # enforce support

            # (b) Data‑consistency (CG)
            rhs = mvue + beta * x
            x = cg_solve(rhs, x0=x, beta=beta)
            x = x * support

    # ── Final refinement: a few iterations at sigma_min ───────────────────
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_min * sigma_min)
    for _ in range(2):                             # two cycles of denoise+CG
        for _ in range(2):
            with torch.no_grad():
                x = net(x, sigma_final)
            x = x * support
        rhs = mvue + beta_final * x
        x = cg_solve(rhs, x0=x, beta=beta_final, x0=x)
        x = x * support

    # ── Total‑Variation refinement (optional, but helpful) ────────────────
    # Apply a few steps of gradient descent on the TV energy to smooth
    # residual aliasing without oversmoothing important edges.
    tv_weight = 0.005
    tv_steps = 30
    tv_stepsize = 0.2
    for _ in range(tv_steps):
        # Compute TV gradient for the two‑channel image
        # Finite differences on both spatial dimensions
        diff_x = x[:, :, 1:, :] - x[:, :, :-1, :]   # (B,2,319,320)
        diff_y = x[:, :, :, 1:] - x[:, :, :, :-1]   # (B,2,320,319)

        # Isotropic TV: sum over channels first, then sqrt of sum of squares
        total = torch.sqrt(
            (diff_x ** 2).sum(dim=1, keepdim=True) +
            (diff_y ** 2).sum(dim=1, keepdim=True) +
            1e-8
        )                                           # (1,1,319,320) for x, (1,1,320,319) for y
        grad = torch.zeros_like(x)
        grad[:, :, 1:, :] += diff_x / total         # ∂TV/∂x (real/imag per channel)
        grad[:, :, :-1, :] -= diff_x / total
        grad[:, :, :, 1:] += diff_y / total
        grad[:, :, :, :-1] -= diff_y / total
        # Sum TV over channels again (since we used sum over channels inside)
        # Actually the above already computed per-channel gradients,
        # so the total gradient is the sum of the two channels' contributions.
        # We'll keep it as is because it effectively applies TV to each channel individually.
        x = x - tv_stepsize * tv_weight * grad
        x = x * support

    return {'recon': x}