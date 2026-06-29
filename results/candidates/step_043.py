import torch
import math

def solve(**kwargs):
    # ------------------- Extract inputs -------------------
    observation = kwargs['observation']        # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']               # (1,2,320,320)
    denoiser    = kwargs['net']                # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ------------------- Precompute A^H y -------------------
    with torch.no_grad():
        zero_img = torch.zeros_like(mvue)
        grad0 = forward_op.gradient(zero_img, observation)   # = -2 A^H y
        Ah_y = -0.5 * grad0                                  # = A^H y

    # ------------------- Parameters -------------------
    sigma_start = 80.0                # < sigma_max = 100
    sigma_end   = max(denoiser.sigma_min, 0.05)   # ~0.05, > sigma_min
    num_outer   = 25                  # sigma levels
    inner_iters = 4                   # ADMM iterations per sigma
    cg_max_iter = 10                  # CG inner iterations
    cg_tol      = 1e-4                # relative residual tolerance
    final_gd_iters = 15               # extra gradient descent steps at the end
    gd_step         = 0.005           # step size for final refinement

    # ------------------- Log-spaced sigma schedule -------------------
    sigmas = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        steps=num_outer,
        device=device
    )

    # ------------------- Initialization -------------------
    x = mvue.clone().detach()
    z = mvue.clone().detach()
    u = torch.zeros_like(x)

    # ------------------- Helper: CG solver -------------------
    def cg_solve(b, x0, rho, max_iter=cg_max_iter, tol=cg_tol):
        """Solve (A^H A + rho I) x = b via CG."""
        x = x0.clone()
        # residual r = b - (A^H A + rho I) x
        # Compute T(x) = 0.5*gradient(x) + Ah_y + rho*x
        with torch.no_grad():
            grad = forward_op.gradient(x, observation)   # 2 A^H(Ax - y)
            T_x = 0.5 * grad + Ah_y + rho * x
        r = b - T_x
        p = r.clone()
        rsq = torch.sum(r * r)
        rsq_init = rsq

        for it in range(max_iter):
            with torch.no_grad():
                grad_p = forward_op.gradient(p, observation)
                T_p = 0.5 * grad_p + Ah_y + rho * p
            Ap = T_p - Ah_y   # better: Ap = (A^H A + rho I) p = T(p) - Ah_y? Actually T(p) = 0.5*grad_p + Ah_y + rho p, so T(p) - Ah_y = 0.5*grad_p + rho p = (A^H A p + rho p). Good.
            # Actually Ap = 0.5 * grad_p + rho * p   (since Ah_y cancels)
            Ap = 0.5 * grad_p + rho * p
            alpha = rsq / (torch.sum(p * Ap) + 1e-8)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r * r)
            if rsq_new < tol * rsq_init:
                break
            beta = rsq_new / (rsq + 1e-8)
            p = r + beta * p
            rsq = rsq_new
        return x

    # ------------------- Main PnP-ADMM loop -------------------
    for sigma in sigmas:
        rho = 1.0 / (sigma ** 2)    # penalty parameter
        for _ in range(inner_iters):
            # Right-hand side: b = A^H y + rho*(z - u)
            b = Ah_y + rho * (z - u)

            # Update x via CG
            x = cg_solve(b, x, rho)

            # Denoising step
            with torch.no_grad():
                # Input to denoiser: x + u, clipped to avoid extreme values
                input_den = torch.clamp(x + u, -10.0, 10.0)
                sigma_tensor = torch.as_tensor(sigma, device=device)
                z = denoiser(input_den, sigma_tensor)

            # Dual variable update
            u = u + (x - z)

    # ------------------- Final data-consistency refinement -------------------
    # Run a few gradient descent steps on the data term only to fine-tune
    for _ in range(final_gd_iters):
        with torch.no_grad():
            g_data = forward_op.gradient(x, observation)
            x = x - gd_step * g_data
            # mild clipping
            x = torch.clamp(x, -10.0, 10.0)

    # ------------------- Return -------------------
    return {'recon': x}