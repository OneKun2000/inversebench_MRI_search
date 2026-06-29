import torch
import math

def solve(**kwargs):
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # move everything to device
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # Lipschitz constant of the data term gradient
    maps = forward_op.maps                     # shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()

    # sigma schedule (log‑spaced from 1.0 down to sigma_min)
    sigma_start = 1.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 20
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    )

    inner_iters = 5          # gradient steps per sigma level
    final_iters = 20         # gradient steps on data term alone

    # initialise from the adjoint estimate
    x = mvue.clone().detach()

    # main reconstruction loop: annealed RED (Regularization by Denoising)
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = sigma.view(1, 1, 1, 1)   # shape broadcastable to (1,2,320,320)
            lam = 1.0 / (sigma_t ** 2)          # regulariser weight
            step = 0.9 / (L_data + lam.item())  # step size ensuring convergence

            for _ in range(inner_iters):
                # data consistency gradient
                grad_data = forward_op.gradient(x, observation)

                # denoised version (minimum mean‑square estimate)
                den = net(x, sigma)

                # regulariser gradient (RED)
                grad_reg = x - den

                # combined update
                x = x - step * (grad_data + lam * grad_reg)

        # final data‑only refinement (no prior)
        step_final = 0.5 / L_data
        for _ in range(final_iters):
            grad_data = forward_op.gradient(x, observation)
            x = x - step_final * grad_data

    return {'recon': x}