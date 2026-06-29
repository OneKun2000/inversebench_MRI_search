import torch
from typing import Dict

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # --------------------------------------------------------------
    # 1. Unpack inputs
    # --------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue = mvue.to(device)
    net = net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # --------------------------------------------------------------
    # 2. Algorithm parameters
    # --------------------------------------------------------------
    num_iter = 30                     # outer iterations
    sigma_max = net.sigma_max         # ~100
    sigma_min = net.sigma_min         # ~0.02
    # log-spaced sigma schedule
    sigma_sched = torch.logspace(
        start=torch.log10(torch.tensor(sigma_max, device=device)),
        end=torch.log10(torch.tensor(sigma_min, device=device)),
        steps=num_iter,
        device=device
    ).tolist()

    lr = 1e-3                         # learning rate for gradient descent
    clamp_range = 3.0                 # clamp image to [-clamp_range, clamp_range]

    # --------------------------------------------------------------
    # 3. Iterative reconstruction
    # --------------------------------------------------------------
    x = mvue.clone().detach()         # initial estimate

    for i in range(num_iter):
        sigma = sigma_sched[i]

        # ----- Denoising step (prior) -----
        with torch.no_grad():
            sigma_tensor = torch.as_tensor(sigma, device=device)
            x_den = net(x, sigma_tensor)   # shape (1, 2, 320, 320)

        # ----- Data-consistency gradient step -----
        grad = forward_op.gradient(x_den, observation)   # ∇_x ‖A(x)-y‖²
        x_new = x_den - lr * grad

        # Clamp to avoid extreme values that may cause NaN
        x_new = torch.clamp(x_new, -clamp_range, clamp_range)
        x = x_new.detach()

    return {'recon': x}