import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Diffusion Posterior Sampling (DPS).
    The pretrained diffusion denoiser guides the reverse diffusion, and the data‑consistency
    gradient is incorporated at each step. The algorithm starts from pure Gaussian noise and
    iteratively refines the estimate.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs          = kwargs['observation']
    forward_op   = kwargs['forward_op']
    mvue         = kwargs['mvue']
    net          = kwargs['net']
    device       = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps    = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)  # (1, 1, 320, 320)

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    sigma_max   = 1.0          # largest noise level (matches typical aliasing)
    sigma_min   = max(net.sigma_min, 0.02)  # smallest allowable sigma
    num_steps   = 50           # number of reverse diffusion steps
    sigma_y     = 0.3          # assumed measurement noise std (controls guidance strength)

    # Geometric schedule from sigma_max down to sigma_min
    sigma_list = torch.logspace(
        start=torch.log10(torch.tensor(sigma_max, device=device)),
        end=torch.log10(torch.tensor(sigma_min, device=device)),
        steps=num_steps,
        device=device
    ).flip(0)   # decreasing order

    # ------------------------------------------------------------------
    # Initialize with pure Gaussian noise at sigma_max
    # ------------------------------------------------------------------
    x = torch.randn_like(mvue) * sigma_max   # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # Reverse diffusion loop with likelihood guidance
    # ------------------------------------------------------------------
    for i in range(num_steps):
        sigma_t = sigma_list[i]                       # current noise level
        # Compute denoised estimate (MMSE)
        with torch.no_grad():
            x_hat = net(x, sigma_t)                   # (1,2,320,320)

        # Data‑consistency gradient (w.r.t. x_hat)
        # gradient = A^H(A(x_hat) - obs)   (multiplied by 2 inside forward_op.gradient)
        grad = forward_op.gradient(x_hat, obs)        # (1,2,320,320)

        # Likelihood score: ∇_{x_hat} log p(obs | x_hat) = - grad / (2 * sigma_y^2)
        # Guidance step magnitude = (sigma_t - sigma_{t-1})   (for i==0, use sigma_t)
        if i < num_steps - 1:
            sigma_prev = sigma_list[i+1]
        else:
            sigma_prev = sigma_min
        step_size = sigma_t - sigma_prev               # always positive

        # Update rule: x_{t-1} = x_hat + (sigma_t - sigma_{t-1}) * guidance
        guidance = - step_size * grad / (2.0 * sigma_y ** 2)
        x = x_hat + guidance

        # Enforce coil support (outside the sensitivity region we know nothing)
        x = x * support

    # ------------------------------------------------------------------
    # Final output (x is already the clean estimate after the last step)
    # ------------------------------------------------------------------
    return {'recon': x}