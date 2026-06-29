import torch
import math

def solve(**kwargs):
    # ----- Extract inputs -----
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ----- Hyperparameters -----
    num_sigma_steps = 35                         # number of decreasing sigma levels
    sigma_start     = 80.0                       # initial sigma (< denoiser.sigma_max~100)
    sigma_end       = 0.03                       # final sigma (> denoiser.sigma_min~0.02)
    cg_max_iter     = 10                         # max CG iterations per sigma step
    cg_tol          = 1e-5                       # relative residual tolerance for CG

    # ----- Sigma schedule (log‑spaced, decreasing) -----
    sigmas = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        steps=num_sigma_steps,
        device=device
    )

    # ----- Pre‑compute A^H y (constant for the entire reconstruction) -----
    with torch.no_grad():
        zero_img = torch.zeros_like(mvue)
        grad_at_zero = forward_op.gradient(zero_img, observation)   # -2 A^H y
        Ah_y = -0.5 * grad_at_zero                                 # A^H y

    # ----- Helper: linear operator T(x) = (A^H A + mu I) x -----
    def T(x, mu):
        # Compute A^H A x without explicitly forming A^H A
        zero_obs = torch.zeros_like(observation)
        # forward_op.gradient(x, zero_obs) = 2 A^H A x
        Ah_A_x = 0.5 * forward_op.gradient(x, zero_obs)
        return Ah_A_x + mu * x

    # ----- Conjugate Gradient Solver for (A^H A + mu I) x = b -----
    def cg_solve(b, x0, mu, max_iter=cg_max_iter, tol=cg_tol):
        x = x0.clone()
        r = b - T(x, mu)
        p = r.clone()
        rsq = torch.sum(r ** 2)
        rsq_init = rsq
        for _ in range(max_iter):
            Ap = T(p, mu)
            alpha = rsq / (torch.sum(p * Ap) + 1e-8)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r ** 2)
            if rsq_new < tol ** 2 * rsq_init:   # use squared residual for tolerance
                break
            beta = rsq_new / (rsq + 1e-8)
            p = r + beta * p
            rsq = rsq_new
        return x

    # ----- Annealed Half‑Quadratic Splitting -----
    # z holds the denoised image, x is the data‑consistent variable
    z = mvue.clone()
    x = mvue.clone()   # warm‑start for the first CG solve

    for sigma in sigmas:
        mu = 1.0 / (sigma ** 2)    # penalty parameter
        # Right‑hand side: A^H y + mu * z
        b = Ah_y + mu * z
        # Solve (A^H A + mu I) x = b
        x = cg_solve(b, x0=x, mu=mu)

        # Denoising step: z = D(x, sigma)
        with torch.no_grad():
            # Clip to a safe range to avoid extreme inputs to the denoiser
            x_clip = torch.clamp(x, -5.0, 5.0)
            z = denoiser(x_clip, sigma)

    # ----- Output the final data‑consistent reconstruction -----
    return {'recon': x}