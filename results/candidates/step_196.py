import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using FISTA with a plug-and-play
    diffusion denoiser.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non-zero)
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    num_iter = 80                # FISTA iterations
    sigma_max = 0.5              # starting noise level
    sigma_min = 0.02             # final noise level (≥ net.sigma_min)
    tau = 0.1                    # gradient step size (data term scaling is 0.5)

    # Pre‑compute the sigma schedule (log‑spaced)
    sigma_list = torch.logspace(
        math.log10(sigma_max), math.log10(sigma_min), num_iter, device=device
    )

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    x = mvue.clone().to(device)
    t = 1.0                     # FISTA momentum parameter
    y = x.clone()               # extrapolated point

    # ------------------------------------------------------------------
    # FISTA loop
    # ------------------------------------------------------------------
    for i in range(num_iter):
        sigma = sigma_list[i]

        # ---- Gradient of data term (0.5 * ||A(x)-y||^2) ----
        # forward_op.gradient returns 2 * A^H (A x - y)
        grad = forward_op.gradient(y, obs)   # shape (1,2,320,320)
        grad = 0.5 * grad                    # now it's the gradient of 0.5*||A(·)-y||^2

        # ---- Proximal step (gradient descent + denoising) ----
        x_new = y - tau * grad

        # Denoise with the pretrained prior (E[ x | x + sigma*eps ])
        sigma_tensor = sigma.unsqueeze(0)    # shape (1,) as expected by net
        with torch.no_grad():
            x_new = net(x_new, sigma_tensor)
        x_new = x_new * support              # enforce support

        # ---- FISTA momentum update ----
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        mu = (t - 1.0) / t_new
        y = x_new + mu * (x_new - x)
        x = x_new
        t = t_new

    # ------------------------------------------------------------------
    # Final data‑consistency refinement (gradient descent, no prior)
    # ------------------------------------------------------------------
    refine_steps = 10
    tau_refine = 0.05          # smaller step to avoid overshoot
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, obs)
        x = x - 0.5 * tau_refine * grad
        x = x * support

    return {'recon': x}