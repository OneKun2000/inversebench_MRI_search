import torch
from torch import nn

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using a plug-and-play diffusion prior.
    """
    # Extract inputs
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Initialise reconstruction with the zero-filled adjoint estimate
    x = mvue.clone().to(device)

    # Mask indicating the coil sensitivity support
    maps = forward_op.maps  # (1, C, 320, 320)
    support_mask = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)  # (1, 1, 320, 320)

    # Sigma schedule (decreasing noise level)
    sigma_schedule = [0.5, 0.2, 0.1, 0.05, 0.02]

    # Number of inner iterations per sigma level
    inner_iters = 5

    # Base step size for gradient descent on data consistency
    step_size = 0.05

    # Iterative reconstruction with progressive denoising
    for sigma in sigma_schedule:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        for _ in range(inner_iters):
            # Data consistency gradient step
            grad = forward_op.gradient(x, observation)
            x = x - step_size * grad

            # Denoising step (diffusion prior)
            with torch.no_grad():
                x = net(x, sigma_tensor)

    # Final data‑consistency refinement (no denoising)
    for _ in range(10):
        grad = forward_op.gradient(x, observation)
        x = x - 0.01 * grad    # smaller step for fine‑tuning

    # Apply support mask to zero out pixels outside the coil sensitivity region
    x = x * support_mask

    return {'recon': x}