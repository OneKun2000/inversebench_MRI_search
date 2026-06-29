import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using ADMM with two complementary priors:
    a learned diffusion denoiser (EDM‑preconditioned) and an analytical total‑variation (TV)
    regularizer.  The diffusion prior captures complex image statistics, while TV enforces
    piecewise smoothness, together reducing aliasing and ringing artifacts more effectively
    than either alone.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps = forward_op.maps                          # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    mu1 = 1.0                     # penalty weight for diffusion prior
    mu2 = 1.0                     # penalty weight for TV prior
    lambda_tv = 0.01              # TV regularization strength
    n_sigma = 12                  # number of noise levels
    inner_iters = 4               # ADMM iterations per sigma level
    cg_iters = 12                 # CG iterations for x‑update

    # Sigma schedule: geometric from sigma_min up to 1.0, then decreasing
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)                     # decreasing order

    # ------------------------------------------------------------------
    # Total‑variation proximal operator (Chambolle's algorithm)
    # ------------------------------------------------------------------
    def tv_prox(f, lam, num_iters=30, tau=0.25):
        """
        Proximal operator for isotropic TV denoising.
        f : (1, 2, 320, 320) tensor
        lam : regularization weight (λ_TV / μ2)
        returns denoised f
        """
        # Dual variables for the two spatial directions (x and y)
        p_x = torch.zeros_like(f)
        p_y = torch.zeros_like(f)
        z = f.clone()
        for _ in range(num_iters):
            # Forward finite differences (gradient of z)
            grad_x = torch.roll(z, -1, dims=-1) - z
            grad_y = torch.roll(z, -1, dims=-2) - z
            # Dual update
            p_x = p_x + tau * grad_x
            p_y = p_y + tau * grad_y
            # Project onto unit ℓ₂ ball
            norm = torch.sqrt(p_x**2 + p_y**2 + 1e-8)
            scaling = torch.clamp(norm, max=1.0) / norm
            p_x = p_x * scaling
            p_y = p_y * scaling
            # Divergence (backward differences)
            div_p = (p_x - torch.roll(p_x, 1, dims=-1)) + \
                    (p_y - torch.roll(p_y, 1, dims=-2))
            # Primal update
            z = f - lam * div_p
        return z

    # ------------------------------------------------------------------
    # Conjugate gradient solver for the x‑update
    #   Solve  L(x) = b   where  L(x) = A^H A x + (μ1+μ2) x
    #   and b = μ1*(z1 - u1) + μ2*(z2 - u2)
    # ------------------------------------------------------------------
    def cg_solve(b, x0, mu1, mu2, max_iters=cg_iters, tol=1e-5):
        x = x0.clone()
        # Initial residual r = b - L(x0)
        # L(x0) = gradient(x0, obs) + (mu1+mu2) * x0
        Lx0 = forward_op.gradient(x0, obs) + (mu1 + mu2) * x0
        r = b - Lx0
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            # Apply L to p
            Lp = forward_op.gradient(p, obs) + (mu1 + mu2) * p
            pLp = torch.dot(p.flatten(), Lp.flatten())
            if pLp <= 0:
                break
            alpha = r_dot / pLp
            x = x + alpha * p
            r = r - alpha * Lp
            new_r_dot = torch.dot(r.flatten(), r.flatten())
            if new_r_dot < tol:
                break
            beta = new_r_dot / r_dot
            p = r + beta * p
            r_dot = new_r_dot
        return x

    # ------------------------------------------------------------------
    # ADMM initialisation
    # ------------------------------------------------------------------
    x = mvue.clone().to(device)
    # Auxiliary variables and Lagrange multipliers
    z1 = mvue.clone()
    z2 = mvue.clone()
    u1 = torch.zeros_like(x)
    u2 = torch.zeros_like(x)

    # ------------------------------------------------------------------
    # Main reconstruction loop over noise levels
    # ------------------------------------------------------------------
    for sigma in sigma_list:
        sigma_tensor = sigma if sigma.ndim > 0 else torch.as_tensor(sigma, device=device)
        # TV denoising weight for this sigma (kept constant, but could be tuned)
        tv_weight = lambda_tv / mu2

        for _ in range(inner_iters):
            # ---- Data‑consistency step (x‑update) ----
            rhs = mu1 * (z1 - u1) + mu2 * (z2 - u2)
            x = cg_solve(rhs, x, mu1, mu2)

            # ---- Diffusion prior step (z1‑update) ----
            with torch.no_grad():
                z1 = net(x + u1, sigma_tensor)
            z1 = z1 * support

            # ---- TV prior step (z2‑update) ----
            z2 = tv_prox(x + u2, tv_weight)
            z2 = z2 * support

            # ---- Lagrange multiplier updates ----
            u1 = u1 + (x - z1)
            u2 = u2 + (x - z2)

    # ------------------------------------------------------------------
    # Final support mask and return
    # ------------------------------------------------------------------
    recon = x * support
    return {'recon': recon}