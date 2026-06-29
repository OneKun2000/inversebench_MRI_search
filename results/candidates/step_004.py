import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser.  Data‑consistency sub‐problems are solved
    with conjugate gradient (CG) for stability and speed.
    """
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are nonzero)
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)  # (1, 1, 320, 320)

    # ------------------------------------------------------------------
    # Regularization weight (lambda) and noise level schedule
    # ------------------------------------------------------------------
    lam = 0.1                                  # fixed regularization strength
    sigma_list = [0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02]
    inner_iters = 5                            # alternating steps per sigma
    cg_iters = 10                              # CG iterations per x update

    # Initialise with the zero‑filled adjoint image
    x = mvue.clone().to(device)

    # ------------------------------------------------------------------
    # Helper: linear operator A^A + beta I  (used in CG)
    # ------------------------------------------------------------------
    def ATA_plus_beta(u, beta):
        """
        Returns (A^A u) + beta * u.
        A^A u = grad(u, obs) + mvue   [because grad = A^A u - A^H y]
        """
        grad_u = forward_op.gradient(u, obs)   # A^A u - mvue
        return grad_u + mvue + beta * u

    # ------------------------------------------------------------------
    # Conjugate gradient solver (standard Hestenes‑Stiefel)
    # ------------------------------------------------------------------
    def cg_solve(b, x0, beta, max_iters=cg_iters, tol=1e-5):
        x = x0.clone()
        r = b - (forward_op.gradient(x, obs) + mvue + beta * x)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
            alpha = r_dot / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            new_r_dot = torch.dot(r.flatten(), r.flatten())
            if new_r_dot < tol:
                break
            beta_cg = new_r_dot / r_dot
            p = r + beta_cg * p
            r_dot = new_r_dot
        return x

    # ------------------------------------------------------------------
    # Main HQS loop over decreasing noise levels
    # ------------------------------------------------------------------
    sigma_tensor = torch.as_tensor(1.0, device=device)   # dummy
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        beta = lam / (sigma * sigma)                     # beta = lambda / sigma^2

        for _ in range(inner_iters):
            # ---- z update: denoise (diffusion prior) ----
            with torch.no_grad():
                z = net(x, sigma_tensor)
            z = z * support                              # enforce support

            # ---- x update: solve (A^A + beta I) x = mvue + beta * z ----
            rhs = mvue + beta * z
            x = cg_solve(rhs, x0=z, beta=beta)

    # ------------------------------------------------------------------
    # Optional final data‑consistency refinement (very small prior weight)
    # ------------------------------------------------------------------
    sigma_final = torch.as_tensor(0.02, device=device)
    beta_final = lam / (sigma_final * sigma_final)
    # One more z denoising (for good measure)
    with torch.no_grad():
        z = net(x, sigma_final)
    z = z * support
    rhs = mvue + beta_final * z
    x = cg_solve(rhs, x0=z, beta=beta_final, max_iters=15)

    # Apply support mask one final time
    x = x * support

    return {'recon': x}