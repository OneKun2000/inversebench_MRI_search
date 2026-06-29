import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Plug‑and‑Play ADMM
    with a pretrained diffusion denoiser.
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

    # ---- Lipschitz constant of data term (for final refinement step size) ----
    maps = forward_op.maps                     # complex, shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()     # Lipschitz constant of gradient
    step_final = 0.5 / L_data

    # ---- Sigma schedule (logarithmic) ----
    sigma_start = 30.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 10
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- ADMM inner parameters ----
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
            rho = 0.1 / sigma   # penalty parameter: stronger at low sigma

            for _ in range(inner_iters):
                # ------ Data subproblem: minimise ||Ax–y||² + ρ ||x – (z–u)||² ------
                # Solve (A^H A + ρ I) x_new = A^H y + ρ (z – u)
                rhs = mvue + rho * (z - u)

                # Conjugate gradient (CG) solver
                x_new = x.clone()                # warm start
                r_k = rhs - (AhA(x_new) + rho * x_new)
                d_k = r_k.clone()
                for _ in range(cg_iters):
                    Ad = AhA(d_k) + rho * d_k
                    # α = r·r / (d·Ad)
                    r_dot = torch.dot(r_k.flatten(), r_k.flatten())
                    d_Ad  = torch.dot(d_k.flatten(), Ad.flatten())
                    alpha = r_dot / (d_Ad + 1e-12)
                    x_new = x_new + alpha * d_k
                    r_new = r_k - alpha * Ad
                    # β = r_new·r_new / r·r
                    r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
                    beta = r_new_dot / (r_dot + 1e-12)
                    d_k = r_new + beta * d_k
                    r_k = r_new

                # ------ Denoising (prior) subproblem ------
                temp = x_new + u
                z_new = net(temp, sigma_t)

                # ------ Dual update ------
                u = u + (x_new - z_new)

                # Move to next iteration
                x = x_new
                z = z_new

        # ---- Final refinement: a few gradient steps (data consistency only) ----
        for _ in range(10):
            grad = forward_op.gradient(x, observation)
            x = x - step_final * grad

    return {'recon': x}