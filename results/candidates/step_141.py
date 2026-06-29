import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Regularization by Denoising (RED)
    with a pretrained diffusion denoiser, solved by Adam optimization with sigma annealing.
    """
    # Unpack inputs
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Move to device and freeze the denoiser
    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # Compute Lipschitz constant of the data‑fidelity gradient
    with torch.no_grad():
        sens_sq_sum = (forward_op.maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L = 2.0 * sens_sq_sum.amax().item()

    # RED hyper‑parameters
    lam          = 0.2              # weight of the denoising prior term
    lr_base      = 0.1 / L          # base learning rate for Adam

    # Sigma schedule (logarithmic from 40 down to sigma_min)
    sigma_max = 40.0
    sigma_min = max(net.sigma_min, 0.02)
    n_levels   = 10
    sigma_vals = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        n_levels,
        device=device
    ).tolist()

    n_iter_per_level = 10            # Adam steps per sigma level

    # Initialize with the zero‑filled adjoint estimate
    x = mvue.clone().requires_grad_(True)

    # Main annealing loop
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)

            # Create a fresh Adam optimizer for each sigma level (reset momentum)
            optimizer = torch.optim.Adam([x], lr=lr_base)

            for _ in range(n_iter_per_level):
                optimizer.zero_grad()

                # Denoising (prior) step
                denoised = net(x, sigma_t)   # D(x, sigma)

                # Gradient of data‑fidelity term
                data_grad = forward_op.gradient(x, observation)

                # Total gradient for RED: ∇f(x) + λ·(x − D(x,σ))
                total_grad = data_grad + lam * (x - denoised)

                # Inject the gradient into x and perform Adam update
                x.grad = total_grad
                optimizer.step()

    # Final data‑only refinement (no prior)
    x.requires_grad_(False)
    step_final = 0.5 / L
    for _ in range(20):
        grad = forward_op.gradient(x, observation)
        x = x - step_final * grad

    return {'recon': x.detach()}