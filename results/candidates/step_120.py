import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using Regularization by Denoising (RED)
    with a pretrained diffusion denoiser and a decreasing noise-level schedule.
    The algorithm alternates between computing the data-consistency gradient and the
    prior gradient derived from the denoiser, performing gradient descent steps.
    """
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # Initialise with zero‑filled adjoint
    x = mvue.clone().to(device)

    # ----- Parameters -----
    lam = 0.08                                 # Regularization weight
    n_sigma = 15                               # Number of noise levels
    inner_steps = 5                            # Gradient steps per sigma level
    step_size_factor = 0.6                     # Step size = factor * sigma^2

    # Noise schedule: geometric from sigma_max down to sigma_min
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        torch.log10(torch.tensor(sigma_min)),
        torch.log10(torch.tensor(sigma_max)),
        n_sigma,
        device=device
    ).flip(0)

    sigma_tensor = torch.zeros(1, device=device)  # reusable scalar

    # ----- Main RED loop -----
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        step_size = step_size_factor * sigma * sigma

        for _ in range(inner_steps):
            # Data-consistency gradient
            grad_data = forward_op.gradient(x, obs)

            # Prior gradient via denoiser (MMSE estimate)
            with torch.no_grad():
                denoised = net(x, sigma_tensor)
            grad_prior = x - denoised

            # Total gradient and update
            grad_total = grad_data + lam * grad_prior
            x = x - step_size * grad_total
            x = x * support          # enforce coil sensitivity support

    # ----- Final refinement at minimum sigma -----
    sigma_ref = torch.as_tensor(sigma_min, device=device)
    step_size_ref = 0.3 * sigma_min * sigma_min   # small step for fine tuning
    with torch.no_grad():
        denoised_ref = net(x, sigma_ref)
    grad_prior_ref = x - denoised_ref
    grad_data_ref = forward_op.gradient(x, obs)
    grad_total_ref = grad_data_ref + lam * grad_prior_ref
    x = x - step_size_ref * grad_total_ref
    x = x * support

    return {'recon': x}