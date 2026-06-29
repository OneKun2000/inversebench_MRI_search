import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via iterative RED (regularization by denoising)
    with a pretrained diffusion denoiser and scheduled noise levels.

    The algorithm performs gradient descent on a combined objective:
        f(x) = ||A(x) - y||^2 + λ(x) * (x - D(x, σ))   (RED regularizer)
    where the regularization strength λ = 1/σ^2 adapts to the current noise level.
    Noise levels are decreased logarithmically, and data‑consistency refinement
    is applied at the end.
    """
    # ---------- Unpack inputs ----------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Move to device and freeze network
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---------- Lipschitz constant of data term ----------
    maps = forward_op.maps                     # complex, shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()      # Lipschitz of gradient of ||A·-y||^2

    # ---------- RED parameter ----------
    # The RED gradient is (I - D_σ)(x). Its Jacobian is bounded by ≈ 2.
    L_red = 2.0

    # ---------- Noise level schedule (logarithmic, descending) ----------
    sigma_min = net.sigma_min   # ~0.02
    sigma_max = net.sigma_max   # ~100
    sigma_start = 30.0
    sigma_end   = max(sigma_min, 0.02)

    num_levels = 12                     # total denoiser calls = num_levels * inner_iters (60)
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    inner_iters = 5                     # gradient steps per noise level

    # ---------- Initialization ----------
    x = mvue.clone()
    # Pre‑compute the adjoint for potential use (not strictly needed here)
    # We will rely on forward_op.gradient for data consistency.

    # ---------- Main loop: RED gradient descent with scheduled σ ----------
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            lam = 1.0 / (sigma * sigma)      # regularization strength = 1/σ^2

            # Lipschitz constant of combined gradient: L_combined ≤ L_data + 2*lam
            step_size = 0.9 / (L_data + lam * L_red)

            for _ in range(inner_iters):
                # Data term gradient
                grad_data = forward_op.gradient(x, observation)

                # Denoiser call → RED regularizer gradient = x - D(x, σ)
                denoised = net(x, sigma_t)
                red_grad = x - denoised

                # Combined gradient
                combined = grad_data + lam * red_grad

                # Gradient descent update
                x = x - step_size * combined

        # ---------- Final data‑consistency refinement (no prior) ----------
        # Use a few gradient steps with a small step size to reduce any remaining data error.
        step_final = 0.5 / L_data
        # Accelerated FISTA‑like momentum
        t_prev = 1.0
        z = x.clone()
        x_prev = x.clone()
        for _ in range(20):
            grad = forward_op.gradient(z, observation)
            x_new = z - step_final * grad
            t_new = (1.0 + math.sqrt(1.0 + 4.0 * t_prev * t_prev)) / 2.0
            z = x_new + ((t_prev - 1.0) / t_new) * (x_new - x_prev)
            x_prev = x_new
            t_prev = t_new
        x = x_new  # final estimate

    return {'recon': x}