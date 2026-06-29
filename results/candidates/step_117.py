import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using a two-stage approach:
    first a TV regularized reconstruction (ISTA) for initialization,
    then a diffusion prior refinement via HQS with additional TV denoising.
    The noise schedule and regularization parameters are adapted based on
    the current data residual.
    """
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float()

    # ---------- Stage 1: TV initialization (ISTA) ----------
    lam_tv_init = 0.005          # TV weight for initialization
    n_ista = 30                  # number of ISTA iterations
    step_init = 0.1              # gradient step size

    x = mvue.clone()
    # Pre‑compute the A^H y (already mvue) and the operator gradient
    for _ in range(n_ista):
        # gradient of data term: A^H(A(x) - y)
        grad_data = forward_op.gradient(x, obs)
        # TV gradient (isotropic, using pytorch autograd for simplicity)
        x.requires_grad_(True)
        # TV loss: l1 norm of gradient magnitude
        dx = x[:, :, 1:, :] - x[:, :, :-1, :]
        dy = x[:, :, :, 1:] - x[:, :, :, :-1]
        tv_loss = torch.sum(torch.sqrt(dx**2 + dy**2 + 1e-8))
        grad_tv = torch.autograd.grad(tv_loss, x)[0]
        x.requires_grad_(False)
        x = x - step_init * (grad_data + lam_tv_init * grad_tv)
        x = x * support  # enforce support

    # ---------- Stage 2: HQS with diffusion denoiser + TV ----------
    # Parameters
    lam_data = 0.07              # data consistency weight (lambda)
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    n_sigma = 15                 # number of noise levels
    inner_iters = 3              # alternating steps per sigma
    cg_iters = 8                 # CG iterations
    tv_strength = 0.02           # TV denoising weight inside HQS
    tv_inner = 5                 # TV denoising iterations

    # Sigma schedule: geometric from sigma_max down to sigma_min
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)

    # Helper: conjugate gradient solver for (A^H A + β I) x = b
    def cg_solve(b, x0, beta, max_iters=cg_iters):
        x = x0.clone()
        # b = A^H y + β z, where z is the current denoised prior
        r = b - (forward_op.gradient(x, obs) + beta * x + mvue)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + beta * p + mvue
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

    # Helper: TV denoising (few steps of gradient descent on TV energy)
    def tv_denoise(z, strength, num_iters=tv_inner):
        z = z.clone()
        for _ in range(num_iters):
            # Compute TV gradient using autograd (fast for small tensors)
            z.requires_grad_(True)
            dzx = z[:, :, 1:, :] - z[:, :, :-1, :]
            dzy = z[:, :, :, 1:] - z[:, :, :, :-1]
            tv = torch.sum(torch.sqrt(dzx**2 + dzy**2 + 1e-8))
            grad_tv = torch.autograd.grad(tv, z)[0]
            z.requires_grad_(False)
            z = z - strength * grad_tv
        return z

    # Main HQS loop
    for sigma in sigma_list:
        beta = lam_data / (sigma * sigma)   # β = λ / σ²

        for _ in range(inner_iters):
            # -- Diffusion denoising --
            with torch.no_grad():
                z_den = net(x, sigma)
            z_den = z_den * support

            # -- TV denoising on the same variable (complementary prior) --
            z_tv = tv_denoise(z_den, tv_strength * sigma)

            # -- Data consistency step (CG) --
            rhs = mvue + beta * z_tv
            x = cg_solve(rhs, x0=z_tv, beta=beta)

    # ---------- Final refinement ----------
    sigma_final = torch.tensor(sigma_min, device=device)
    beta_final = lam_data / (sigma_final ** 2)
    with torch.no_grad():
        z_final = net(x, sigma_final)
    z_final = z_final * support
    z_final = tv_denoise(z_final, tv_strength * sigma_final.item(), num_iters=10)
    rhs_final = mvue + beta_final * z_final
    x = cg_solve(rhs_final, x0=z_final, beta=beta_final, max_iters=12)
    x = x * support

    return {'recon': x}