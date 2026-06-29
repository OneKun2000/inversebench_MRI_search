import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using score-based gradient descent
    with an EDM denoiser.  The algorithm performs repeated descent steps on the
    negative log-posterior, where the prior gradient is approximated via the
    denoiser.  An annealed noise schedule is employed, and a final conjugate
    gradient (CG) refinement enforces data consistency.
    """
    # ----- Extract inputs -----
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps                         # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ----- Parameters -----
    lambda_prior = 1.0                             # weight of the prior (log-posterior balancing)
    inner_iters = 3                                # gradient steps per noise level
    n_levels = 15                                  # number of noise levels
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0                                # typical aliasing level of mvue
    step_size = 0.05                               # base step size

    # Logarithmic schedule from sigma_max down to sigma_min
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_levels, device=device
    ).flip(0)                                      # decreasing order

    # ----- Initialise with the zero-filled adjoint -----
    x = mvue.clone().to(device)

    # ----- Main loop: score-based gradient descent -----
    for sigma in sigma_list:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        beta_prior = 1.0 / (sigma * sigma)         # scaling for the score

        for _ in range(inner_iters):
            # Score approximation: (D(x,sigma) - x) / sigma^2
            with torch.no_grad():
                denoised = net(x, sigma_tensor)    # D(x, sigma)
            score = (denoised - x) * beta_prior    # ∇ log p_sigma(x)

            # Data consistency gradient
            data_grad = forward_op.gradient(x, obs)

            # Combined gradient of negative log-posterior
            grad = data_grad - lambda_prior * score

            # Update with gradient descent, step size scaled by current sigma
            eta = step_size * sigma                 # larger steps when sigma large
            x = x - eta * grad

            # Enforce coil support (outside-coil pixels are forced to zero)
            x = x * support

    # ----- Final refinement: denoising + CG data consistency -----
    sigma_ref = torch.as_tensor(sigma_min, device=device)
    with torch.no_grad():
        x_den = net(x, sigma_ref)
    x_den = x_den * support

    # CG to solve (A^H A + β I) x = A^H y + β x_den
    beta_ref = 0.01 / (sigma_min * sigma_min)       # small regularization
    rhs = mvue + beta_ref * x_den

    cg_iters = 15
    # Initialise CG
    x_cg = x_den.clone()
    # Residual: r = rhs - (A^H A + β I) x_cg
    # A^H A x = 0.5 * gradient(x, obs) + mvue
    def AhAx_plus_betaI(v):
        return 0.5 * forward_op.gradient(v, obs) + mvue + beta_ref * v

    r = rhs - AhAx_plus_betaI(x_cg)
    p = r.clone()
    r_dot = torch.dot(r.flatten(), r.flatten())
    for _ in range(cg_iters):
        Ap = AhAx_plus_betaI(p)
        pAp = torch.dot(p.flatten(), Ap.flatten())
        if pAp <= 0:
            break
        alpha = r_dot / pAp
        x_cg = x_cg + alpha * p
        r = r - alpha * Ap
        r_dot_new = torch.dot(r.flatten(), r.flatten())
        if r_dot_new < 1e-8:
            break
        beta_cg = r_dot_new / r_dot
        p = r + beta_cg * p
        r_dot = r_dot_new

    x = x_cg * support

    return {'recon': x}