import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using gradient‑based optimisation
    with a denoising regulariser (RED) derived from a pretrained diffusion prior.
    The loss  L(x) = ||A(x) - y||² + λ · (1/σ²) · ||x - D_σ(x)||²  is minimised
    by gradient descent with an annealing schedule on σ.
    """
    # ── Extract inputs ──────────────────────────────────────────────────────
    obs         = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps    = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)  # (1,1,320,320)

    # ── Parameters ─────────────────────────────────────────────────────────
    lam       = 0.12          # weight of the denoising regulariser
    step      = 0.08          # gradient descent step size
    n_inner   = 5             # number of gradient steps per noise level
    n_levels  = 12            # number of noise levels on a log‑linear scale

    # Noise level schedule (logarithmic from sigma_max down to sigma_min)
    sigma_min = net.sigma_min   # ≈ 0.02
    sigma_max = net.sigma_max   # ≈ 100, but we start from a moderate value
    sigma_start = 1.0          # empirically chosen – large enough to smooth aliasing
    sigma_end   = sigma_min

    # Generate schedule (log‑linear spacing)
    sigma_list = torch.logspace(
        math.log10(sigma_start), math.log10(sigma_end), n_levels, device=device
    )

    # ── Initialise with the zero‑filled adjoint ────────────────────────────
    x = mvue.clone().to(device)

    # ── Optimisation loop (annealed gradient descent with RED) ────────────
    for sigma in sigma_list:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        # pre‑compute factor 1/σ² for the regulariser gradient
        inv_sigma2 = 1.0 / (sigma * sigma)

        for _ in range(n_inner):
            # Denoising step (diffusion prior) – no gradients needed
            with torch.no_grad():
                denoised = net(x, sigma_tensor)

            # Gradient of the data‑consistency term: ∇_x ||A(x) - y||²
            data_grad = forward_op.gradient(x, obs)   # shape (1,2,320,320)

            # Gradient of the denoising regulariser (RED)
            prior_grad = (x - denoised) * inv_sigma2

            # Combined gradient
            total_grad = data_grad + lam * prior_grad

            # Gradient descent update
            x = x - step * total_grad

            # Enforce coil‑sensitivity support (outside is unconstrained)
            x = x * support

    # ── Optional final denoising at the smallest noise level ──────────────
    with torch.no_grad():
        x = net(x, torch.as_tensor(sigma_min, device=device))
    x = x * support

    return {'recon': x}