import torch
from typing import Dict

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # Unpack inputs
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Move all tensors to device
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # Algorithm parameters
    num_iter = 30                     # number of outer iterations
    sigma_max = net.sigma_max         # ~100
    sigma_min = net.sigma_min         # ~0.02
    gamma = 0.1                       # step‑size scale factor

    # Log‑spaced sigma schedule (descending)
    sigma_sched = torch.logspace(
        start=torch.log10(torch.tensor(sigma_max, device=device)),
        end=torch.log10(torch.tensor(sigma_min, device=device)),
        steps=num_iter,
        device=device
    )

    # Initialise reconstruction
    x = mvue.clone().detach()

    for i in range(num_iter):
        sigma = sigma_sched[i]

        # Data‑consistency gradient
        grad = forward_op.gradient(x, observation)      # ∇_x ‖A(x) – y‖²

        # Normalise gradient so that update magnitude ≈ gamma * sigma
        grad_norm = grad.norm() + 1e-8
        lr = gamma * sigma / grad_norm                  # elementwise scaling

        # Gradient descent step
        x_grad = x - lr * grad

        # Denoising step (prior)
        with torch.no_grad():
            sigma_tensor = sigma.view(1)
            x_new = net(x_grad, sigma_tensor)            # D(x_grad, sigma)

        x = x_new.detach()

    return {'recon': x}