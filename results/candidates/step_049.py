import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using gradient descent with
    Regularization by Denoising (RED) and a pretrained diffusion denoiser.
    """
    # Unpack inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non-zero)
    maps = forward_op.maps                             # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # Hyperparameters
    lam = 0.08                         # Regularisation weight
    momentum = 0.9                     # Nesterov momentum factor
    n_sigma = 12                       # Number of noise levels
    inner_iters = 3                    # Gradient steps per sigma level
    step_factor = 0.05                 # Base step size factor (multiplied by σ²)

    # Noise schedule: geometric from sigma_max to sigma_min
    sigma_max = 1.0
    sigma_min = max(net.sigma_min, 0.02)
    sigma_list = torch.logspace(
        torch.log10(torch.tensor(sigma_max)),
        torch.log10(torch.tensor(sigma_min)),
        n_sigma,
        device=device
    )   # already decreasing because logspace default is increasing? Actually torch.logspace(start, end, steps) goes from 10^start to 10^end, inclusive. With start=log10(sigma_max) and end=log10(sigma_min), it will be decreasing. Let's ensure.
    # Make sure it's decreasing
    sigma_list = sigma_list.flip(0) if sigma_list[0] < sigma_list[-1] else sigma_list

    # Initialise with zero-filled adjoint
    x = mvue.clone().to(device) * support

    # Velocity for Nesterov momentum
    v = torch.zeros_like(x)

    # Main reconstruction loop
    for sigma in sigma_list:
        sigma_tensor = sigma.unsqueeze(0) if sigma.dim() == 0 else sigma
        step_size = step_factor * (sigma.item() ** 2)   # scalar step size

        for _ in range(inner_iters):
            # ── Data consistency gradient ──
            # forward_op.gradient returns ∇_x ||A(x)-y||^2 (sum, not mean)
            g_data = forward_op.gradient(x, obs)

            # ── RED prior gradient ──
            with torch.no_grad():
                x_denoised = net(x, sigma_tensor)   # D(x, σ)
            g_prior = (x - x_denoised) / (sigma.item() ** 2)

            # Total gradient + Nesterov update
            g_total = g_data + lam * g_prior
            v = momentum * v + g_total
            x = x - step_size * v
            x = x * support   # enforce coil support

    # ── Final data‑consistency refinement (no prior) ──
    # Use a few gradient steps on the data term only
    step_ref = 5e-3
    for _ in range(10):
        g_data = forward_op.gradient(x, obs)
        x = x - step_ref * g_data
        x = x * support

    return {'recon': x}