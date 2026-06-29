import torch
from math import log10

def solve(**kwargs):
    # -------------------------------------------------------------------------
    # 1. Unpack inputs and set up
    # -------------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Ensure everything is on the correct device
    observation = observation.to(device)
    mvue = mvue.to(device)
    net = net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # -------------------------------------------------------------------------
    # 2. Parameters
    # -------------------------------------------------------------------------
    num_iters = 30                     # outer iterations (network evaluations)
    sigma_start = 1.0                  # initial noise level (moderate)
    sigma_end = net.sigma_min          # final noise level (≈0.02)
    # Logarithmic schedule from sigma_start down to sigma_end
    sigma_sched = torch.logspace(
        start=log10(sigma_start),
        end=log10(sigma_end),
        steps=num_iters,
        device=device
    )

    cg_iters = 5                       # conjugate gradient iterations per outer step
    # Zero reference for computing A^H A in CG
    zero_obs = torch.zeros_like(observation)

    # -------------------------------------------------------------------------
    # 3. Helper: compute A^H A x
    # -------------------------------------------------------------------------
    def AhA(x):
        # forward_op.gradient(x, 0) = 2 * A^H (A x)
        grad = forward_op.gradient(x, zero_obs)
        return 0.5 * grad

    # -------------------------------------------------------------------------
    # 4. Conjugate gradient solver for (A^H A + α I) x = b
    # -------------------------------------------------------------------------
    def cg_solve(b, x0, alpha, niter=cg_iters):
        x = x0.clone()
        r = b - AhA(x) - alpha * x
        p = r.clone()
        rsold = torch.dot(r.flatten(), r.flatten())
        for _ in range(niter):
            Ap = AhA(p) + alpha * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            tau = rsold / pAp
            x = x + tau * p
            r = r - tau * Ap
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew < 1e-12:
                break
            beta = rsnew / rsold
            p = r + beta * p
            rsold = rsnew
        return x

    # -------------------------------------------------------------------------
    # 5. Main HQS loop
    # -------------------------------------------------------------------------
    x = mvue.clone().detach()   # initial reconstruction

    for i in range(num_iters):
        sigma = sigma_sched[i]
        # Denoising step (prior)
        with torch.no_grad():
            z = net(x, sigma)

        # Data‑consistency step: solve (A^H A + α I) x = A^H y + α z
        alpha = 0.5 / (sigma ** 2 + 1e-12)   # α = 1/(2σ²)
        b = mvue + alpha * z                  # RHS: A^H y + α z
        x = cg_solve(b, x0=z, alpha=alpha)

        # Safety clamp to avoid extreme values (rarely needed)
        x = x.clamp(-100.0, 100.0)

    # -------------------------------------------------------------------------
    # 6. Final refinement: a few CG steps without the prior
    # -------------------------------------------------------------------------
    # Use a small regularization α (0.01) to keep the system invertible
    alpha_final = 0.01
    b_final = mvue + alpha_final * x
    x = cg_solve(b_final, x0=x, alpha=alpha_final, niter=10)

    return {'recon': x}