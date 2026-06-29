import torch
import math

def solve(**kwargs):
    """
    Three‑block ADMM combining a diffusion denoiser (learned prior) with total variation (TV).
    The ADMM splits the variable into x (image), z_den (denoised estimate), and z_tv (TV‑regularized).
    The denoiser is used as the proximal operator for the learned prior, and TV is solved via
    a few Chambolle–Pock iterations. The algorithm starts from the adjoint estimate and
    gradually reduces the noise level, with adaptive penalty parameters.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Lipschitz constant for later step sizes (not used directly) ----
    maps = forward_op.maps                     # complex (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()

    # ---- Sigma schedule (logarithmic, 12 levels) ----
    sigma_start = 30.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 12
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- ADMM parameters ----
    inner_iters = 4          # ADMM iterations per sigma level
    cg_iters_min = 10        # CG iterations (minimum, used at high sigma)
    cg_iters_max = 20        # CG iterations (maximum, used at low sigma)
    tv_inner = 8             # Chambolle–Pock iterations for TV subproblem
    # TV weight (fixed across sigma levels)
    lambda_tv = 0.08

    # ---- Initialize variables ----
    x = mvue.clone()                              # primal image
    z_den = mvue.clone()                          # denoised auxiliary
    z_tv  = mvue.clone()                          # TV‑regularized auxiliary
    u_den = torch.zeros_like(x)                   # scaled dual variable for denoiser
    u_tv  = torch.zeros_like(x)                   # scaled dual variable for TV

    zero_obs = torch.zeros_like(observation)      # used for A^H A computation
    def AhA(img):
        """Return A^H A(img) using the gradient of the squared norm."""
        return 0.5 * forward_op.gradient(img, zero_obs)

    # ---- Pre‑compute A^H y (mvue is A^H y) ----
    rhs_base = mvue.clone()

    # ---- Helper: TV proximal (Chambolle–Pock for isotropic TV) ----
    def prox_tv(v, lam):
        """
        Solve argmin_z 0.5*||z - v||^2 + lam * TV(z) where TV is isotropic
        for a 2‑channel image (B,2,H,W). lam > 0.
        Uses fixed iterations of the primal‑dual algorithm.
        """
        B, C, H, W = v.shape
        # Forward finite‑difference operator (x and y gradient)
        # Gradient of each channel: ∇z = (∇_x z, ∇_y z)
        # We'll work with a dual variable p of shape (B, 2, C, H, W) or (B, 2, H, W) per channel?
        # Simpler: treat each channel independently, combine at the end.
        # For efficiency, we can stack channels in batch dimension? But let's keep it simple.
        # We'll loop over channels (only 2), so overhead is small.
        z = v.clone().detach()
        # Stepsize parameters (satisfy sigma_p * tau_p < 1)
        sigma_p = 0.5
        tau_p   = 0.5
        theta   = 1.0
        # Initialize dual variable p: for each channel, p of shape (2, H, W) (gradient components)
        p = torch.zeros(2, C, H, W, device=v.device, dtype=v.dtype)  # (2, C, H, W)
        # Lagrange multiplier scale: lam
        for _ in range(tv_inner):
            # Gradient of current iterate z
            # ∇z = (∂_x z, ∂_y z) with shape (2, C, H, W)
            grad_z = torch.stack([
                torch.cat([z[:, :, :, 1:] - z[:, :, :, :-1], torch.zeros_like(z[:, :, :, -1:, :])], dim=3),  # ∂x (axis=3)
                torch.cat([z[:, :, 1:, :] - z[:, :, :-1, :], torch.zeros_like(z[:, :, -1:, :])], dim=2)   # ∂y (axis=2)
            ], dim=0)  # (2, C, H, W)
            # Dual update: p = prox_{σ * TV*}(p + σ * ∇(z̄))
            # TV* is the dual norm indicator of ||·||_∞ ≤ 1, i.e. projection onto L2 ball of radius 1 at each pixel.
            # Actually for isotropic TV, the dual update is: p = (p + σ*∇z) / max(1, ||p + σ*∇z||_2)
            # where ||·||_2 is computed over the two gradient components.
            q = p + sigma_p * grad_z  # (2, C, H, W)
            # Norm over the two gradient directions: (C, H, W)
            norm_q = torch.sqrt(q[0]**2 + q[1]**2 + 1e-12)  # (C, H, W)
            # Projection: p_new = q / max(1, norm_q)
            factor = torch.clamp(norm_q, min=1.0)  # (C, H, W)
            p_new = q / factor.unsqueeze(0)        # (2, C, H, W)
            # Primal update: z = z - τ * div(p_new)
            # Divergence div(p) = ∂_x p_x + ∂_y p_y
            # zero padding at boundaries
            p_x = p_new[0]   # (C, H, W)
            p_y = p_new[1]   # (C, H, W)
            div_p = torch.zeros_like(z)
            div_p[:, :, :, :-1] += p_x[:, :, :, :-1] - p_x[:, :, :, 1:]
            div_p[:, :, :, -1:] += p_x[:, :, :, -1:]  # (boundary: no derivative)
            div_p[:, :, :-1, :] += p_y[:, :, :-1, :] - p_y[:, :, 1:, :]
            div_p[:, :, -1:, :] += p_y[:, :, -1:, :]  # boundary
            z_new = z - tau_p * div_p
            # Over-relaxation for next gradient evaluation
            z_bar = z_new + theta * (z_new - z)
            # Update for next iteration
            z = z_new
            p = p_new
            # (Optionally clamp z to valid range, but not necessary)
        return z

    # ---- Main ADMM loop (no gradients on network) ----
    with torch.no_grad():
        for idx, sigma in enumerate(sigma_vals):
            sigma_t = torch.as_tensor(sigma, device=device)
            # Penalty parameters: stronger coupling at lower sigma
            rho = 0.08 / sigma
            # Use more CG iterations at low sigma
            cg_iters = int(cg_iters_min + (cg_iters_max - cg_iters_min) * (idx / (num_levels - 1)))
            # TV effective weight for the TV subproblem
            lam_eff = lambda_tv / rho

            for _ in range(inner_iters):
                # ---- Data subproblem: solve (A^H A + 2ρ I) x = A^H y + ρ*(z_den - u_den) + ρ*(z_tv - u_tv) ----
                rhs = rhs_base + rho * (z_den - u_den) + rho * (z_tv - u_tv)
                # CG
                x_new = x.clone()
                r_k = rhs - (AhA(x_new) + 2*rho * x_new)
                d_k = r_k.clone()
                for _ in range(cg_iters):
                    Ad = AhA(d_k) + 2*rho * d_k
                    r_dot = torch.dot(r_k.flatten(), r_k.flatten())
                    d_Ad  = torch.dot(d_k.flatten(), Ad.flatten())
                    alpha = r_dot / (d_Ad + 1e-12)
                    x_new = x_new + alpha * d_k
                    r_new = r_k - alpha * Ad
                    r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
                    beta = r_new_dot / (r_dot + 1e-12)
                    d_k = r_new + beta * d_k
                    r_k = r_new
                # ---- Denoising subproblem ----
                temp_den = x_new + u_den
                z_den_new = net(temp_den, sigma_t)
                # ---- TV subproblem ----
                temp_tv = x_new + u_tv
                z_tv_new = prox_tv(temp_tv, lam_eff)
                # ---- Dual updates ----
                u_den = u_den + (x_new - z_den_new)
                u_tv  = u_tv  + (x_new - z_tv_new)
                # Advance variables
                x = x_new
                z_den = z_den_new
                z_tv  = z_tv_new

        # ---- Final data‑consistency refinement (CG on data term only) ----
        # Solve A^H A x = A^H y starting from current x
        rhs_final = rhs_base
        for _ in range(25):
            r_k = rhs_final - AhA(x)
            d_k = r_k.clone()
            for _ in range(20):
                Ad = AhA(d_k)
                r_dot = torch.dot(r_k.flatten(), r_k.flatten())
                d_Ad  = torch.dot(d_k.flatten(), Ad.flatten())
                alpha = r_dot / (d_Ad + 1e-12)
                x = x + alpha * d_k
                r_new = r_k - alpha * Ad
                r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
                beta = r_new_dot / (r_dot + 1e-12)
                d_k = r_new + beta * d_k
                r_k = r_new

    return {'recon': x}