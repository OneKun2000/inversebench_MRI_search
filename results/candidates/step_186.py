import torch
import math

def solve(**kwargs):
    """
    Refined Plug‑and‑Play ADMM for accelerated multi‑coil MRI reconstruction.

    Improvements over previous attempts:
    - Noise injection before applying the denoiser, ensuring that the denoiser
      always sees an image at the correct noise level (sigma).
    - Extended sigma schedule (40 levels from sigma_max=100 down to sigma_min).
    - More ADMM inner iterations per level.
    - Fine‑tuned step sizes and a final data‑consistency refinement.
    """

    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and freeze network ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Compute Lipschitz constant of data term (used for final refinement) ----
    maps = forward_op.maps                     # complex, shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()     # Lipschitz constant of gradient
    step_final = 0.5 / L_data

    # ---- Sigma schedule (logarithmic, 40 levels) ----
    sigma_start = 100.0               # start from the maximum sigma
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 40
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- ADMM parameters ----
    inner_iters = 3          # number of ADMM blocks per sigma level
    cg_iters    = 10         # conjugate gradient iterations per data subproblem

    # ---- Initialize ADMM variables ----
    x = mvue.clone()                              # primal variable (image)
    z = mvue.clone()                              # auxiliary variable (denoised)
    u = torch.zeros_like(x)                       # dual variable (scaled Lagrange multiplier)
    zero_obs = torch.zeros_like(observation)       # all‑zero k‑space for A^H A computation

    # ---- Helper: compute A^H A (as a function) ----
    def AhA(img):
        # gradient of ||A(img)||^2 = 2 * A^H A(img)
        return 0.5 * forward_op.gradient(img, zero_obs)

    # ---- Main ADMM loop (no gradients needed) ----
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            # Penalty parameter: stronger at low sigma
            rho = 0.1 / sigma

            for _ in range(inner_iters):
                # ------ Data subproblem ------
                # Solve (A^H A + ρ I) x_new = A^H y + ρ (z – u)
                rhs = mvue + rho * (z - u)

                # Conjugate gradient (CG) solver
                x_new = x.clone()                # warm start
                r_k = rhs - (AhA(x_new) + rho * x_new)
                d_k = r_k.clone()
                for _ in range(cg_iters):
                    Ad = AhA(d_k) + rho * d_k
                    r_dot = torch.dot(r_k.flatten(), r_k.flatten())
                    d_Ad  = torch.dot(d_k.flatten(), Ad.flatten())
                    alpha = r_dot / (d_Ad + 1e-12)
                    x_new = x_new + alpha * d_k
                    r_new = r_k - alpha * Ad
                    r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
                    beta = r_new_dot / (r_dot + 1e-12)
                    d_k = r_new + beta * d_k
                    r_k = r_new

                # ------ Denoising subproblem with noise injection ------
                # Add Gaussian noise so that the input to the denoiser is exactly
                # at the current noise level sigma.
                noise = torch.randn_like(x_new)
                noisy = x_new + u + sigma * noise
                z_new = net(noisy, sigma_t)

                # ------ Dual update ------
                u = u + (x_new - z_new)

                # Move to next iteration
                x = x_new
                z = z_new

        # ---- Final data‑consistency refinement (no prior) ----
        for _ in range(20):
            grad = forward_op.gradient(x, observation)
            x = x - step_final * grad

    return {'recon': x}