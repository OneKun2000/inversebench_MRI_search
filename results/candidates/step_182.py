import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Regularization by Denoising (RED)
    with Nesterov acceleration and a pretrained diffusion denoiser.
    """
    # -------- Unpack inputs and set up --------
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Move everything to the correct device and freeze the network
    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ------- Lipschitz constant of the data term -------
    maps = forward_op.maps                     # complex (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()     # Lipschitz of ∇||Ax–y||²

    # ------- Sigma schedule (logarithmic, decreasing) -------
    sigma_start = 20.0                         # start with strong denoising
    sigma_end   = max(net.sigma_min, 0.02)     # end at minimal noise
    num_levels  = 12
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    inner_iters = 5                            # Nesterov steps per sigma level

    # ------- Regularization weight coefficient -------
    # In RED the regularizer gradient is lambda * (x – D(x, sigma)).
    # Setting lambda = 1/sigma² balances the scale of the prior and data term.
    eta = 1.0

    # ------- Initialise from the adjoint estimate -------
    x = mvue.clone()

    # ------- Main reconstruction loop (no gradients required) -------
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.full((), sigma, device=device)
            lam = eta / (sigma * sigma)        # lambda for this level

            # Nesterov momentum state
            z = x.clone()                      # auxiliary point
            t_prev = 1.0
            x_prev = x.clone()

            for _ in range(inner_iters):
                # Data term gradient
                grad_data = forward_op.gradient(z, observation)

                # Prior term gradient (x – D(x, sigma))
                denoised = net(z, sigma_t)     # D(z, sigma)
                grad_prior = z - denoised

                # Total gradient and gradient descent step
                grad_total = grad_data + lam * grad_prior
                tau = 1.0 / (L_data + lam)     # step size ensures convergence
                x_new = z - tau * grad_total

                # Nesterov momentum update
                t_new = (1.0 + math.sqrt(1.0 + 4.0 * t_prev * t_prev)) / 2.0
                z = x_new + ((t_prev - 1.0) / t_new) * (x_new - x_prev)

                # Advance
                x_prev = x.clone()
                x = x_new.clone()
                t_prev = t_new

        # -------- Final data‑consistency refinement (no prior) --------
        step_final = 0.5 / L_data
        for _ in range(20):
            grad = forward_op.gradient(x, observation)
            x = x - step_final * grad

        # -------- Optional final denoising (clean up any remaining noise) --------
        sigma_final = net.sigma_min
        x = net(x, torch.full((), sigma_final, device=device))

    return {'recon': x}