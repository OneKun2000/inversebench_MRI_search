import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser, enhanced by:
      - Preconditioned conjugate gradient (PCG) for fast data‑consistency solution,
      - A few CG iterations to obtain a better initialisation than mvue,
      - A lightweight total variation (TV) denoising step after each diffusion update
        to combine learned and classical edge‑preserving priors.

    The algorithm satisfies the 120‑second time budget.
    """
    # Unpack inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps = forward_op.maps                         # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Helper: diagonal preconditioner for PCG
    # Use sum of squared coil sensitivities – a simple diagonal approximation
    # of A^H A (ignoring the sampling mask).
    # ------------------------------------------------------------------
    diag = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    # Clamp to avoid zero / division by zero
    diag = diag.clamp(min=1e-8)

    # ------------------------------------------------------------------
    # Initialisation: a few CG iterations for the data‑only least‑squares problem
    # Solve (A^H A) x = mvue
    # ------------------------------------------------------------------
    x0 = mvue.clone()
    # Standard CG for normal equations (no preconditioner yet – fast enough)
    def data_only_cg(b, x_init, max_iters=10, tol=1e-5):
        x = x_init.clone()
        r = b - forward_op.gradient(x, obs)   # = mvue - (A^H A x - mvue)?? 
        # Actually gradient is A^H A x - mvue, so r = mvue - gradient = 2*mvue - A^H A x ?
        # Let's derive: gradient = A^H(Ax - y) = A^H A x - A^H y = A^H A x - mvue.
        # We want r = A^H y - A^H A x = mvue - (A^H A x) = - (gradient) because gradient = A^H A x - mvue.
        # So r = - gradient.
        r = -forward_op.gradient(x, obs)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs)   # A^H A p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            new_r_dot = torch.dot(r.flatten(), r.flatten())
            if new_r_dot < tol:
                break
            beta = new_r_dot / r_dot
            p = r + beta * p
            r_dot = new_r_dot
        return x

    # Warm‑start with the data‑only least‑squares solution (10 CG iterations)
    x = data_only_cg(mvue, x0, max_iters=10)
    x = x * support

    # ------------------------------------------------------------------
    # HQS parameters
    # ------------------------------------------------------------------
    lam = 0.1
    n_sigma = 20
    inner_iters = 3
    cg_iters = 8

    # sigma schedule: geometric from 1.0 down to net.sigma_min
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # ------------------------------------------------------------------
    # TV denoising (lightweight) for an image with shape (1,2,320,320)
    # ------------------------------------------------------------------
    def tv_denoise(img, strength=0.02, num_iters=5):
        """Gradient descent on anisotropic TV for real/imag channels."""
        img = img.clone()
        for _ in range(num_iters):
            grad_x = torch.diff(img, dim=3, prepend=img[..., :1])  # partial gradient x
            grad_y = torch.diff(img, dim=2, prepend=img[:, :, :1, :])  # partial gradient y
            # TV gradient: div( sign(grad) )  (subgradient of l1)
            # Use soft approximation: grad / (|grad| + eps)
            eps = 1e-8
            div_x = grad_x / (grad_x.abs() + eps)
            div_y = grad_y / (grad_y.abs() + eps)
            # divergence
            div_x = torch.diff(div_x, dim=3, prepend=torch.zeros_like(div_x[..., :1]))
            div_y = torch.diff(div_y, dim=2, prepend=torch.zeros_like(div_y[:, :, :1, :]))
            tv_grad = div_x + div_y
            img = img - strength * tv_grad
        return img

    # ------------------------------------------------------------------
    # PCG solver for (A^H A + beta I) x = rhs
    # ------------------------------------------------------------------
    def pcg_solve(rhs, x0, beta, max_iters=cg_iters, tol=1e-6):
        # Preconditioner: inverse of the diagonal of (A^H A + beta I)
        M_inv = 1.0 / (diag + beta)   # element‑wise
        x = x0.clone()
        # r = rhs - (A^H A x + beta x) = rhs - (grad(x,obs) + mvue + beta x)
        r = rhs - (forward_op.gradient(x, obs) + mvue + beta * x)
        z = M_inv * r
        p = z.clone()
        r_dot = torch.dot(r.flatten(), z.flatten())
        for _ in range(max_iters):
            # Ap = (A^H A + beta I) p = grad(p,obs) + mvue + beta p
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
            p_Ap = torch.dot(p.flatten(), Ap.flatten())
            if p_Ap <= 0:
                break
            alpha = r_dot / p_Ap
            x = x + alpha * p
            r = r - alpha * Ap
            z = M_inv * r
            new_r_dot = torch.dot(r.flatten(), z.flatten())
            if new_r_dot < tol:
                break
            beta_cg = new_r_dot / r_dot
            p = z + beta_cg * p
            r_dot = new_r_dot
        return x

    # ------------------------------------------------------------------
    # Main HQS loop with decreasing sigma
    # ------------------------------------------------------------------
    sigma_tensor = torch.as_tensor(1.0, device=device)
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        beta = lam / (sigma * sigma)

        for _ in range(inner_iters):
            # ---- Denoising step (diffusion prior + TV) ----
            with torch.no_grad():
                z = net(x, sigma_tensor)
            # Apply lightweight TV denoising to the diffusion output
            z = tv_denoise(z)
            z = z * support

            # ---- Data consistency step (PCG) ----
            rhs = mvue + beta * z
            x = pcg_solve(rhs, x0=z, beta=beta)

    # ------------------------------------------------------------------
    # Final refinement: one more step with smallest sigma
    # ------------------------------------------------------------------
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_final * sigma_final)
    with torch.no_grad():
        z = net(x, sigma_final)
    z = tv_denoise(z)
    z = z * support
    rhs = mvue + beta_final * z
    x = pcg_solve(rhs, x0=z, beta=beta_final, max_iters=15)

    x = x * support

    return {'recon': x}