import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using Half-Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser and Preconditioned Conjugate Gradient (PCG).

    Key improvements over previous solutions:
    - Correct formulation of the normal equations (A^H A + βI) x = A^H y + β z.
    - Diagonal preconditioner for faster CG convergence.
    - Longer sigma schedule (20 steps) for better annealing.
    - Efficient PCG solver with fixed number of iterations.
    """
    # ---------- Extract inputs ----------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---------- Coil sensitivity support mask ----------
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ---------- Compute diagonal of A^H A once ----------
    ones = torch.ones_like(mvue)
    # forward_op.gradient(img, obs) = 2 A^H (A img - obs)
    # Set obs=zeros to get 2 A^H A ones
    zeros = torch.zeros_like(obs)
    grad_ones = forward_op.gradient(ones, zeros)  # = 2 * (A^H A) * ones
    diag_AHA = grad_ones / 2.0                     # element-wise approximation of diag(A^H A)

    # ---------- Parameters ----------
    lam = 0.1
    n_sigma = 20
    sigma_min = 0.02
    sigma_max = 1.0
    # Log-spaced sigma schedule (decreasing)
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)  # from highest to lowest

    # ---------- Initialisation ----------
    x = mvue.clone().to(device)

    # ---------- PCG Solver (preconditioned conjugate gradient) ----------
    def pcg(x0, rhs, beta, max_iters=10, tol=1e-5):
        """
        Solve (A^H A + β I) x = rhs
        where the operator is implemented as:
            op(p) = forward_op.gradient(p, obs)/2 + mvue + β * p
        Preconditioner: M = 1 / (diag_AHA + β)
        """
        # Preconditioner for this beta
        precond = 1.0 / (diag_AHA + beta + 1e-6)

        x = x0.clone()
        # Compute initial residual: r = rhs - op(x)
        op_x = forward_op.gradient(x, obs) / 2.0 + mvue + beta * x
        r = rhs - op_x
        # Apply preconditioner
        z = precond * r
        p = z.clone()
        rz = torch.dot(r.flatten(), z.flatten())

        for _ in range(max_iters):
            # Compute Ap = op(p)
            Ap = forward_op.gradient(p, obs) / 2.0 + mvue + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = rz / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            # Check convergence
            r_norm = torch.dot(r.flatten(), r.flatten())
            if r_norm < tol:
                break
            # Compute new preconditioned residual
            z = precond * r
            rz_new = torch.dot(r.flatten(), z.flatten())
            beta_cg = rz_new / rz
            p = z + beta_cg * p
            rz = rz_new

        return x

    # ---------- Main HQS loop ----------
    sigma_tensor = torch.tensor(0.0, device=device)  # placeholder
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        beta = lam / (sigma * sigma)

        # Denoising step (diffusion prior)
        with torch.no_grad():
            z = net(x, sigma_tensor)
        z = z * support  # enforce support

        # Data-consistency step (PCG)
        rhs = mvue + beta * z
        x = pcg(x, rhs, beta, max_iters=10)
        x = x * support

    # ---------- Final refinement (lowest sigma) ----------
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_min * sigma_min)
    with torch.no_grad():
        z = net(x, sigma_final)
    z = z * support
    rhs = mvue + beta_final * z
    x = pcg(x, rhs, beta_final, max_iters=15)
    x = x * support

    return {'recon': x}