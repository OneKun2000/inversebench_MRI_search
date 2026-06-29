import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Plug‑and‑Play ADMM
    with adaptive penalty and a pretrained diffusion denoiser.
    """
    # ------------------------------------------------------------------------
    # Unpack inputs
    # ------------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------------
    # Lipschitz constant of the data term (for step size bounds / CG scaling)
    # The gradient Lipschitz constant L = 2 * max(sum_c |S_c|^2)
    # ------------------------------------------------------------------------
    maps = forward_op.maps                     # complex, shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()     # Lipschitz constant

    # ------------------------------------------------------------------------
    # Sigma schedule (logarithmic, 15 levels)
    # ------------------------------------------------------------------------
    sigma_start = 50.0
    sigma_end   = max(net.sigma_min, 0.02)     # 0.02
    num_levels  = 15
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ------------------------------------------------------------------------
    # ADMM parameters
    # ------------------------------------------------------------------------
    inner_iters = 5          # number of ADMM iterations per sigma level
    cg_iters    = 15         # conjugate gradient iterations per data subproblem

    # ------------------------------------------------------------------------
    # Helper: compute A^H A (as in the ADMM subproblem) via the gradient
    # ------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)   # zero observation for A^H A
    def AhA(img):
        # gradient of ||A(img)||^2 = 2 * A^H A(img)
        return 0.5 * forward_op.gradient(img, zero_obs)

    # ------------------------------------------------------------------------
    # Initialize ADMM variables
    # ------------------------------------------------------------------------
    x = mvue.clone()          # primal variable
    z = mvue.clone()          # auxiliary variable (denoised image)
    u = torch.zeros_like(x)   # scaled Lagrange multiplier

    # ------------------------------------------------------------------------
    # Main ADMM loop (no gradients needed)
    # ------------------------------------------------------------------------
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)

            # Initial penalty parameter : stronger at lower sigma
            rho = 0.2 / sigma

            for _ in range(inner_iters):
                # ---- Data subproblem: solve (A^H A + rho I) x_new = A^H y + rho (z - u) ----
                rhs = mvue + rho * (z - u)

                # Conjugate gradient solver (warm start from current x)
                x_new = x.clone()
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

                # ---- Denoising prior subproblem ----
                temp = x_new + u
                z_new = net(temp, sigma_t)

                # ---- Dual update ----
                u = u + (x_new - z_new)

                # ---- Adaptive penalty update (residual balancing) ----
                # primal residual: r = x_new - z_new
                # dual residual:   s = -rho * (z_new - z)
                # adjust rho so that ||r|| ≈ ||s|| (within a factor)
                with torch.no_grad():
                    r_norm = torch.norm(x_new - z_new)
                    s_norm = torch.norm(-rho * (z_new - z))
                    mu = 10.0
                    factor = 1.5
                    if r_norm > mu * s_norm + 1e-8:
                        rho *= factor
                    elif s_norm > mu * r_norm + 1e-8:
                        rho /= factor
                # keep rho within reasonable bounds
                rho = max(1e-6, min(rho, 1e6))

                # Update variables for next iteration
                x = x_new
                z = z_new

        # --------------------------------------------------------------------
        # Final data‑consistency refinement (no prior)
        # --------------------------------------------------------------------
        # Solve min_x ||A(x) - observation||^2 using conjugate gradient
        # with warm start from the current x.
        # The gradient of the data term is used: grad = 2 * A^H(A(x) - y)
        # We solve the normal equations: A^H A x = A^H y
        RHS = mvue  # already A^H y

        def data_grad(x):
            return forward_op.gradient(x, observation)  # = 2 * A^H(A(x)-y)

        # Apply CG to the linear system A^H A x = RHS
        x_ref = x.clone()
        r_k = RHS - AhA(x_ref)           # negative gradient of ||Ax-y||^2 / 2
        # Actually we want to solve A^H A x = RHS, so residual = RHS - A^H A x
        d_k = r_k.clone()
        cg_iters_final = 25
        for _ in range(cg_iters_final):
            Ad = AhA(d_k)
            r_dot = torch.dot(r_k.flatten(), r_k.flatten())
            d_Ad  = torch.dot(d_k.flatten(), Ad.flatten())
            alpha = r_dot / (d_Ad + 1e-12)
            x_ref = x_ref + alpha * d_k
            r_new = r_k - alpha * Ad
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            beta = r_new_dot / (r_dot + 1e-12)
            d_k = r_new + beta * d_k
            r_k = r_new

        x = x_ref

    return {'recon': x}