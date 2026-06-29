import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Preconditioned ADMM
    with a pretrained diffusion denoiser.

    The method improves upon standard PnP‑ADMM by:
      – using a preconditioned conjugate gradient (PCG) solver for the data
        sub‑problem, accelerated by the diagonal of A^H A;
      – a carefully tuned schedule of the penalty parameter ρ ∝ 1/σ²,
        matching the denoiser’s noise level;
      – a continuation on σ from 30 down to the model’s σ_min, with 12 levels;
      – a final data‑consistency refinement via gradient descent.
    """
    # ---- Unpack inputs ----------------------------------------------------
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Move to device, freeze network
    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Pre‑compute quantities used many times ----------------------------
    maps = forward_op.maps                    # complex coil maps (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
        # Lipschitz constant of data term (for final refinement step size)
        L_data = 2.0 * sens_sq_sum.amax().item()

    # A^H A operator (without the data consistency term)
    zero_obs = torch.zeros_like(observation)   # all‑zero k‑space
    def AhA(img):
        """Return A^H A(img) for img of shape (1,2,320,320)."""
        # gradient of ||A(img)||² = 2 * A^H A(img)
        return 0.5 * forward_op.gradient(img, zero_obs)

    # ---- Parameters --------------------------------------------------------
    sigma_start = 30.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 12                           # sigma levels
    inner_iters = 3                            # ADMM iterations per level
    pcg_iters   = 8                            # PCG iterations for data sub‑problem
    refine_steps = 20                          # final gradient steps

    # Sigma schedule (logarithmic)
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- ADMM variables ----------------------------------------------------
    x = mvue.clone()                           # primal variable
    z = mvue.clone()                           # auxiliary (denoised)
    u = torch.zeros_like(x)                    # scaled Lagrange multiplier

    # ---- Main ADMM loop (no gradient tracking on the denoiser) -----------
    with torch.no_grad():
        for sigma in sigma_vals:
            # Penalty parameter: strong denoising at high σ, strong data
            # consistency at low σ.  ρ ∝ 1/σ² matches the denoiser's noise model.
            rho = 0.3 / (sigma * sigma)

            # Preconditioner for PCG: 1/(diag(A^H A) + ρ)
            # sens_sq_sum has shape (1,1,320,320) → expand to (1,2,320,320)
            precond = 1.0 / (sens_sq_sum + rho)   # shape (1,1,320,320)
            precond = precond.expand(-1, 2, -1, -1)  # (1,2,320,320)

            # Right‑hand side of the data sub‑problem: A^H y + ρ (z - u)
            rhs = mvue + rho * (z - u)

            for _ in range(inner_iters):
                # ========== Data sub‑problem ==========
                # Solve (A^H A + ρ I) x_new = rhs via PCG
                x_new = x.clone()              # warm start
                # Initial residual
                Ax0 = AhA(x_new) + rho * x_new
                r_k = rhs - Ax0
                # Apply preconditioner
                p_k = precond * r_k
                # CG iterate
                for _ in range(pcg_iters):
                    Ap = AhA(p_k) + rho * p_k
                    # scalar step length α
                    r_dot = torch.dot(r_k.flatten(), r_k.flatten())
                    p_Ap  = torch.dot(p_k.flatten(), Ap.flatten())
                    alpha = r_dot / (p_Ap + 1e-12)
                    x_new = x_new + alpha * p_k
                    r_new = r_k - alpha * Ap
                    # β for conjugate direction
                    r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
                    beta = r_new_dot / (r_dot + 1e-12)
                    p_k = precond * r_new + beta * p_k
                    r_k = r_new

                # ========== Denoising (prior) sub‑problem ==========
                # The variable (x_new + u) is interpreted as a noisy image
                # contaminated with noise of standard deviation σ.
                sigma_t = torch.as_tensor(sigma, device=device)
                z_new = net(x_new + u, sigma_t)

                # ========== Dual update ==========
                u = u + (x_new - z_new)

                # Accept the new iterate
                x = x_new
                z = z_new

        # ---- Final data‑consistency refinement (no prior) ----------------
        step = 0.5 / L_data                   # safe gradient step size
        for _ in range(refine_steps):
            grad = forward_op.gradient(x, observation)
            x = x - step * grad

    return {'recon': x}