import torch
from typing import Dict

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    """
    Accelerated multi-coil MRI reconstruction using Half-Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser as the image prior.

    The method alternates between denoising (prior step) and solving a data-consistency
    subproblem via conjugate gradient (CG). The noise level sigma is decreased
    logarithmically from `sigma_max` to `sigma_min` over outer iterations, ensuring
    stable convergence.

    Args:
        **kwargs: Must contain:
            observation (torch.Tensor): undersampled k-space data (1, 2, 320, 320)
            forward_op (MultiCoilMRI): forward operator with gradient, forward, etc.
            mvue (torch.Tensor): zero-filled adjoint estimate (1, 2, 320, 320)
            net (callable): pretrained denoiser D(x, sigma)
            device (str, optional): device, default "cuda:0"

    Returns:
        dict: {'recon': reconstructed image of shape (1, 2, 320, 320)}
    """
    # ------------------------------------------------------------------
    # 1. Unpack inputs
    # ------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Move to device and set network to evaluation mode
    observation = observation.to(device)
    mvue = mvue.to(device)
    net = net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------
    # 2. Algorithm parameters
    # ------------------------------------------------------------------
    # Number of HQS outer iterations
    num_outer = 15
    # Noise schedule: from sigma_max (100) down to sigma_min (0.02)
    sigma_max = net.sigma_max
    sigma_min = net.sigma_min
    sigma_sched = torch.logspace(
        start=torch.log10(torch.tensor(sigma_max, device=device)),
        end=torch.log10(torch.tensor(sigma_min, device=device)),
        steps=num_outer,
        device=device
    )

    # CG parameters
    max_cg_iter = 20
    cg_tol = 1e-6

    # ------------------------------------------------------------------
    # 3. Precomputation: A^H y (adjoint of observation) – already mvue
    # ------------------------------------------------------------------
    y_adj = mvue  # shape (1, 2, 320, 320)

    # For computing A^H A v we need a zero observation tensor
    zeros_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 4. HQS iterative reconstruction
    # ------------------------------------------------------------------
    # Initialize with the zero-filled adjoint
    x = mvue.clone()

    for outer_iter in range(num_outer):
        sigma = sigma_sched[outer_iter].item()
        beta = 1.0 / (sigma ** 2)   # regularization parameter

        # ----- Prior step: denoise current estimate at noise level sigma -----
        with torch.no_grad():
            sigma_tensor = torch.as_tensor(sigma, device=device)
            z = net(x, sigma_tensor)  # shape (1, 2, 320, 320)

        # ----- Data‑consistency step: solve (A^H A + beta I) x = A^H y + beta z -----
        # r.h.s.
        rhs = y_adj + beta * z

        # Initial guess for CG: current x (or z)
        x_cg = x.clone()

        # Conjugate gradient solver
        r = rhs - (0.5 * forward_op.gradient(x_cg, zeros_obs) + beta * x_cg)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())

        if r_dot <= cg_tol:
            # Already converged
            pass
        else:
            for cg_iter in range(max_cg_iter):
                # Compute A^H A p
                AHA_p = 0.5 * forward_op.gradient(p, zeros_obs)  # 2*A^H A p, so divide by 2
                # Full operator: (A^H A + beta I) p
                Ap = AHA_p + beta * p

                p_dot_Ap = torch.dot(p.flatten(), Ap.flatten())
                if p_dot_Ap.abs() < 1e-12:
                    break

                alpha = r_dot / p_dot_Ap
                x_cg = x_cg + alpha * p
                r = r - alpha * Ap
                r_dot_new = torch.dot(r.flatten(), r.flatten())
                if r_dot_new < cg_tol:
                    break
                beta_cg = r_dot_new / r_dot
                p = r + beta_cg * p
                r_dot = r_dot_new

        x = x_cg.detach()

    # Return final reconstruction
    return {'recon': x}