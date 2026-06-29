import torch
from typing import Callable

def conjugate_gradient_least_squares(
    forward_op,
    observation: torch.Tensor,
    x_prior: torch.Tensor,
    lam: float,
    x_init: torch.Tensor,
    num_iters: int = 15,
    tol: float = 1e-6,
) -> torch.Tensor:
    """
    Solve (A^H A + lam * I) x = A^H y + lam * x_prior using conjugate gradient.

    The forward operator A is accessed via forward_op.forward and the gradient
    function forward_op.gradient. The gradient w.r.t. a batch img, given an
    observation obs, is 2 * A^H (A img - obs). This enables computing A^H A v as
    0.5 * gradient(v, 0) (since 0.5 * gradient(v, 0) = A^H A v).
    """
    b = -0.5 * forward_op.gradient(torch.zeros_like(x_prior), observation) + lam * x_prior
    x = x_init.clone()
    r = b - (-0.5 * forward_op.gradient(x, observation) + lam * x)  # r = b - M x
    p = r.clone()
    r_dot = (r * r).sum()
    if r_dot < tol:
        return x

    zeros_obs = torch.zeros_like(observation)
    for _ in range(num_iters):
        # M p = (A^H A + lam I) p
        A_p = forward_op.forward(p)
        AHA_p = 0.5 * forward_op.gradient(p, zeros_obs)  # A^H A p
        M_p = AHA_p + lam * p
        p_dot_Mp = (p * M_p).sum()
        if p_dot_Mp <= 0:
            break
        alpha = r_dot / p_dot_Mp
        x = x + alpha * p
        r_new = r - alpha * M_p
        r_new_dot = (r_new * r_new).sum()
        if r_new_dot < tol:
            break
        beta = r_new_dot / r_dot
        p = r_new + beta * p
        r = r_new
        r_dot = r_new_dot
    return x


def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Regularization by Denoising (RED)
    with a pretrained diffusion denoiser as the prior. The data‑consistency step is
    solved exactly (in the least‑squares sense) via conjugate gradient for each
    outer iteration, providing stable convergence.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and set network to eval mode ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Parameters ----
    num_outer = 12               # number of RED iterations
    num_cg = 18                  # CG inner iterations
    sigma_min = net.sigma_min
    sigma_max = net.sigma_max
    sigma_start = 1.0            # initial noise level (must be ≤ sigma_max)
    sigma_end = sigma_min        # final noise level
    sigma_data = net.sigma_data   # 0.5

    # Logarithmic noise schedule
    sigma_sched = torch.logspace(
        start=torch.log10(torch.tensor(sigma_start, device=device)),
        end=torch.log10(torch.tensor(sigma_end, device=device)),
        steps=num_outer,
        device=device,
    )

    # ---- Initialise with the zero‑filled adjoint ----
    x = mvue.clone().detach()

    # ---- RED main loop ----
    for outer_idx in range(num_outer):
        sigma = sigma_sched[outer_idx].item()

        # Prior step: denoise the current image
        with torch.no_grad():
            sigma_tensor = torch.as_tensor(sigma, device=device)
            x_prior = net(x, sigma_tensor)          # D(x, sigma)

        # Data consistency step: solve (A^H A + λ I) x = A^H y + λ x_prior
        # Choose λ = (σ_data / σ)^2  (standard in RED for Gaussian denoisers)
        lam = (sigma_data / sigma) ** 2

        x = conjugate_gradient_least_squares(
            forward_op,
            observation,
            x_prior,
            lam,
            x_init=x,
            num_iters=num_cg,
            tol=1e-6,
        )

        # (Optional) Clipping to prevent extreme outliers – safe because
        # image intensity is bounded by typical MRI magnitude (0 … a few).
        # Using 5 * sigma_data = 2.5 as a generous bound.
        with torch.no_grad():
            x.clamp_(-2.5, 2.5)

    # ---- Final data‑consistency refinement (light) ----
    # One extra gradient descent step without denoising
    with torch.no_grad():
        grad = forward_op.gradient(x, observation)
        step = 1e-3 * (x.norm() / (grad.norm() + 1e-8))
        x = x - step * grad

    return {'recon': x}