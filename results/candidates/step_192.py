import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps  # shape (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float()  # (1, 1, 320, 320)

    # ------------------------------------------------------------------
    # Total‑variation denoising helper (applied to each channel separately)
    # ------------------------------------------------------------------
    def tv_denoise(z, gamma, iters=10, step=0.1):
        """
        Minimises ||u - z||^2 + gamma * (TV(u_real) + TV(u_imag)).
        Uses gradient descent for a fixed number of iterations.
        """
        u = z.clone()
        # Pre‑compute anisotropic finite‑difference gradients
        for _ in range(iters):
            # Gradient of TV w.r.t. u (isotropic approximation per channel)
            grad_tv = torch.zeros_like(u)
            for ch in range(2):
                uc = u[:, ch, :, :]
                # Horizontal and vertical differences
                dx = torch.diff(uc, dim=2)
                dy = torch.diff(uc, dim=1)
                # Norm of gradient (avoid division by zero)
                norm = torch.sqrt(dx[:, :, :-1]**2 + dy[:, :, :-1]**2 + 1e-8)
                # Divergence of (∇u / |∇u|)
                div = torch.zeros_like(uc)
                # Contribution from horizontal
                div[:, :, 1:-1] = dx[:, :, :-1] / norm
                div[:, :, 1:-1] -= dx[:, :, 1:] / (norm[:, :, 1:] + 1e-8)
                # Contribution from vertical
                div[:, 1:-1, :] += dy[:, :-1, :] / norm
                div[:, 1:-1, :] -= dy[:, 1:, :] / (norm[:, 1:, :] + 1e-8)
                # Boundary conditions (zero outside) – handled implicitly
                grad_tv[:, ch, :, :] = div
            # Gradient of data term: (u - z)
            grad_data = u - z
            # Combined gradient
            grad = grad_data + gamma * grad_tv
            # Gradient descent step
            u = u - step * grad
        return u

    # ------------------------------------------------------------------
    # Conjugate gradient solver for (AᴴA + βI) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, x0, beta, max_iters=12, tol=1e-5):
        """
        Solves (AᴴA + βI) x = b.
        Operator Op(x) = AᴴA x + β x = (gradient(x,obs)/2 + mvue) + β x.
        """
        x = x0.clone()
        # Initial residual r = b - Op(x)
        op_x = (forward_op.gradient(x, obs) / 2.0) + mvue + beta * x
        r = b - op_x
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for it in range(max_iters):
            op_p = (forward_op.gradient(p, obs) / 2.0) + mvue + beta * p
            p_dot_opp = torch.dot(p.flatten(), op_p.flatten())
            alpha = r_dot / p_dot_opp
            x = x + alpha * p
            r = r - alpha * op_p
            new_r_dot = torch.dot(r.flatten(), r.flatten())
            if new_r_dot < tol:
                break
            beta_cg = new_r_dot / r_dot
            p = r + beta_cg * p
            r_dot = new_r_dot
        return x

    # ------------------------------------------------------------------
    # Initialization: denoise the zero‑filled adjoint
    # ------------------------------------------------------------------
    sigma_init = 0.5
    sigma_tensor = torch.as_tensor(sigma_init, device=device)
    with torch.no_grad():
        x = net(mvue, sigma_tensor)
    x = x * support

    # ------------------------------------------------------------------
    # HQS parameters
    # ------------------------------------------------------------------
    lam = 0.15                        # weight of data consistency
    sigma_min = 0.02
    sigma_max = 0.5
    n_steps = 12                      # number of sigma levels
    inner_iters = 3                   # alternations per sigma level
    cg_iters = 12                     # CG iterations per x‑update
    tv_gamma = 0.005                  # TV regularization weight
    tv_iters = 10                     # TV denoising iterations

    # Geometric sigma schedule
    sigma_list = [sigma_max * (sigma_min / sigma_max) ** (i / (n_steps - 1))
                  for i in range(n_steps)]

    # ------------------------------------------------------------------
    # Main HQS loop
    # ------------------------------------------------------------------
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        beta = lam / (sigma * sigma)       # β = λ / σ²

        for _ in range(inner_iters):
            # ---- Denoising step (diffusion prior) ----
            with torch.no_grad():
                z = net(x, sigma_tensor)
            # ---- TV denoising step ----
            z = tv_denoise(z, tv_gamma, iters=tv_iters)
            z = z * support
            # ---- Data‑consistency step (CG) ----
            rhs = mvue + beta * z          # right‑hand side: Aᴴy + β z
            x = cg_solve(rhs, x0=z, beta=beta, max_iters=cg_iters)

    # ------------------------------------------------------------------
    # Final refinement at smallest sigma
    # ------------------------------------------------------------------
    sigma_final = sigma_min
    sigma_tensor.fill_(sigma_final)
    beta_final = lam / (sigma_final * sigma_final)
    with torch.no_grad():
        z = net(x, sigma_tensor)
    z = tv_denoise(z, tv_gamma, iters=tv_iters)
    z = z * support
    rhs = mvue + beta_final * z
    x = cg_solve(rhs, x0=z, beta=beta_final, max_iters=20)

    # ------------------------------------------------------------------
    # Apply support mask and return
    # ------------------------------------------------------------------
    recon = x * support
    return {'recon': recon}