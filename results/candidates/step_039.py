import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a diffusion denoiser and a final TV regularisation step.
    """
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps = forward_op.maps                         # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    lam = 0.1                                      # fixed regularisation strength
    n_sigma = 25                                   # number of sigma levels
    cg_iters = 5                                   # CG iterations per x update
    tv_lambda = 0.005                              # TV regularisation weight (post‑processing)
    tv_iter = 30                                   # number of TV gradient descent steps
    tv_step = 0.1                                  # step size for TV gradient descent

    # Sigma schedule: geometric from sigma_max = 5 down to sigma_min = 0.02
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 5.0
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)                                       # decreasing order

    # Initialise with the zero‑filled adjoint image
    x = mvue.clone().to(device)

    # ------------------------------------------------------------------
    # Helper: dot product on flattened tensors
    # ------------------------------------------------------------------
    def dot(a, b):
        return torch.dot(a.flatten(), b.flatten())

    # ------------------------------------------------------------------
    # Conjugate gradient solver for (A^H A + β I) x = rhs
    # ------------------------------------------------------------------
    def cg_solve(rhs, x0, beta):
        x = x0.clone()
        r = rhs - (forward_op.gradient(x, obs) + mvue + beta * x)
        p = r.clone()
        rdot = dot(r, r)
        for _ in range(cg_iters):
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
            pAp = dot(p, Ap)
            if pAp <= 0:
                break
            alpha = rdot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rdot_new = dot(r, r)
            if rdot_new < 1e-6:
                break
            beta_cg = rdot_new / rdot
            p = r + beta_cg * p
            rdot = rdot_new
        return x

    # ------------------------------------------------------------------
    # TV denoising (primal gradient descent for the ROF model)
    # ------------------------------------------------------------------
    def tv_denoise(x0, lambd, num_iter, step):
        # x0: (1,2,320,320)
        x = x0.clone()
        # Finite difference kernels
        # Gradient in x-direction (horizontal)
        grad_kernel_x = torch.tensor([[[-1., 1.]]], device=device).view(1,1,1,2)
        # Gradient in y-direction (vertical)
        grad_kernel_y = torch.tensor([[[-1.], [1.]]], device=device).view(1,1,2,1)
        # Reflection padding for boundary
        pad = (0,1,0,1)  # left, right, top, bottom
        for _ in range(num_iter):
            # Compute forward differences
            x_pad = torch.nn.functional.pad(x, pad, mode='reflect')
            gx = torch.nn.functional.conv2d(x_pad, grad_kernel_x)  # (1,2,320,320)
            gy = torch.nn.functional.conv2d(x_pad, grad_kernel_y)  # (1,2,320,320)
            # Gradient magnitude (per channel, then sum channels)
            g_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)  # avoid division by zero
            # Normalised gradient
            nx = gx / g_mag
            ny = gy / g_mag
            # Divergence (backward difference)
            # Pad nx and ny for backward difference
            nx_pad = torch.nn.functional.pad(nx, (1,0,0,0), mode='reflect')
            ny_pad = torch.nn.functional.pad(ny, (0,0,1,0), mode='reflect')
            div = (nx_pad[:, :, :, 0] - nx_pad[:, :, :, 1]) + \
                  (ny_pad[:, :, 0, :] - ny_pad[:, :, 1, :])
            # Gradient descent update
            x = x - step * ((x - x0) + lambd * div.unsqueeze(-1).unsqueeze(-1))
        return x

    # ------------------------------------------------------------------
    # Main HQS loop over decreasing noise levels
    # ------------------------------------------------------------------
    sigma_tensor = torch.as_tensor(1.0, device=device)
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        # Denoising step (diffusion prior)
        with torch.no_grad():
            z = net(x, sigma_tensor)
        z = z * support                              # enforce support

        # Data‑consistency step (CG)
        beta = lam / (sigma * sigma)
        rhs = mvue + beta * z
        x = cg_solve(rhs, x0=z, beta=beta)

    # Final refinement with lowest sigma (one extra step)
    sigma_ref = torch.as_tensor(sigma_min, device=device)
    with torch.no_grad():
        z = net(x, sigma_ref)
    z = z * support
    beta_ref = lam / (sigma_ref * sigma_ref)
    rhs = mvue + beta_ref * z
    x = cg_solve(rhs, x0=z, beta=beta_ref)

    # Post‑processing: TV denoising
    x = tv_denoise(x, tv_lambda, tv_iter, tv_step)
    x = x * support

    return {'recon': x}