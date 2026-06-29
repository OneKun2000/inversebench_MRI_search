import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction via a simplified
    denoising diffusion posterior sampling (DPS) approach.

    The algorithm performs a reverse diffusion process of length T,
    where at each step the pretrained EDM denoiser provides the
    posterior mean estimate x0_hat. A gradient of the data fidelity
    term w.r.t. the current noisy image is computed through the
    denoiser, and the update combines a DDIM‑like predictor step
    with a data‑consistency correction.

    This formulation differs from the plug‑and‑play ADMM used in
    Solutions 1 and 2, and directly exploits the diffusion prior.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device, set network to eval mode ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Diffusion hyperparameters ----
    T = 30                        # number of reverse steps
    sigma_min = net.sigma_min     # ~0.02
    sigma_max = net.sigma_max     # ~100

    # Logarithmic schedule from sigma_max down to sigma_min
    sigma_vals = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        T,
        device=device
    )   # shape (T,)

    # ---- Initialisation: start from the zero‑filled adjoint estimate
    #      corrupted by noise of level sigma_max ----
    noise = torch.randn_like(mvue)
    x = mvue + sigma_max * noise   # shape (1,2,320,320)

    # ---- Reverse diffusion loop ----
    for t in range(T - 1, -1, -1):
        sigma_current = sigma_vals[t].item()
        sigma_prev = sigma_vals[t - 1].item() if t > 0 else 0.0

        # Enable gradients for this step (the denoiser is frozen,
        # but we need gradients w.r.t. the input x)
        x.requires_grad_(True)

        # ----- 1. Denoise: estimate clean image -----
        sigma_tensor = torch.as_tensor(sigma_current, device=device)
        # net(x, sigma) returns E[x | x + sigma*eps]
        x0_hat = net(x, sigma_tensor)   # forward pass through the denoiser

        # ----- 2. Compute data‑consistency gradient w.r.t. x -----
        #    ∇_x ||A(x0_hat) - observation||^2   (backprop through denoiser)
        Ax_hat = forward_op.forward(x0_hat)   # (1,2,320,320)
        # Loss = sum of squared residuals (real and imaginary)
        loss = ((Ax_hat - observation) ** 2).sum()
        grad = torch.autograd.grad(loss, x, retain_graph=False)[0]
        # detach and continue without gradients
        x = x.detach()
        x0_hat = x0_hat.detach()
        grad = grad.detach()

        # ----- 3. Update x using DDIM‑like predictor + data correction -----
        if t > 0:
            # DDIM forward step (inverse of the forward diffusion)
            alpha = sigma_prev / sigma_current
            x_pred = (1 - alpha) * x0_hat + alpha * x

            # Data‑consistency correction (step size proportional to sigma drop)
            # ρ is a step size; we use 1.0 as a default (can be tuned smaller)
            correction = 1.0 * grad * (sigma_current - sigma_prev)
            x = x_pred - correction
        else:
            # Final step: simply use the denoised estimate
            x = x0_hat

    # ---- Return reconstruction ----
    return {'recon': x}