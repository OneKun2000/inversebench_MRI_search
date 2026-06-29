import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using a pretrained diffusion denoiser
    as a plug-and-play prior with gradient normalization and noise scheduling.
    """
    # Unpack inputs
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Ensure tensors are on device
    observation = observation.to(device)
    mvue = mvue.to(device)
    net = net.to(device)
    net.eval()  # inference mode
    for p in net.parameters():
        p.requires_grad = False

    # Algorithm parameters
    num_iters = 100           # total number of PnP iterations
    step_base = 0.1           # base step size for normalized gradient
    sigma_start = 20.0        # starting noise level (must be <= net.sigma_max)
    sigma_end = net.sigma_min # final noise level

    # Noise schedule: logarithmic decay from sigma_start to sigma_end
    sigma_sched = torch.logspace(
        start=torch.log10(torch.tensor(sigma_start)),
        end=torch.log10(torch.tensor(sigma_end)),
        steps=num_iters,
        device=device
    )

    # Initialise reconstruction with the zero-filled adjoint estimate
    x = mvue.clone().detach()

    # Main PnP loop
    for i in range(num_iters):
        sigma = sigma_sched[i].item()

        # --- Data consistency step: normalized gradient descent ---
        with torch.no_grad():
            grad = forward_op.gradient(x, observation)
            # Normalize gradient to unit L2 norm (avoid exploding steps)
            grad_flat = grad.flatten()
            gnorm = grad_flat.norm()
            if gnorm > 1e-8:
                grad = grad / gnorm
            # Take a step of fixed size in the negative gradient direction
            x = x - step_base * grad

        # --- Prior step: apply the denoiser at current noise level ---
        with torch.no_grad():
            sigma_tensor = torch.as_tensor(sigma, device=device)
            x = net(x, sigma_tensor)

    # Optional: one final data‑consistency step without denoising
    with torch.no_grad():
        grad = forward_op.gradient(x, observation)
        step = step_base * 0.5  # smaller step
        x = x - step * grad / (grad.flatten().norm() + 1e-8)

    return {'recon': x}