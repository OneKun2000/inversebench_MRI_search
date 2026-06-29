import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser as the image prior.

    The data‑consistency subproblem is solved by conjugate gradient (CG) for accuracy,
    and the denoiser noise level is decreased on a logarithmic schedule from σ_max to σ_min.
    Several inner iterations are performed per noise level to refine the solution,
    and a final gradient‑descent step enforces data consistency without the prior.
    """
    # ── Unpack inputs ───────────────────────────────────────────────
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ── Move to device and freeze network ───────────────────────────
    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ── Pre‑compute the zero observation for the A^H A operator ─────
    zeros_obs = torch.zeros_like(observation)

    def AhA(v):
        """Return A^H A v = (1/2) * gradient(v, zeros)."""
        return 0.5 * forward_op.gradient(v, zeros_obs)

    # ── Conjugate gradient solver for (A^H A + β I) x = b ──────────
    def cg_solve(b, x_init, beta, cg_iters=12):
        b = b.contiguous()
        x = x_init.contiguous()
        r = b - (AhA(x) + beta * x)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())

        for _ in range(cg_iters):
            M_p = AhA(p) + beta * p
            p_dot_Mp = torch.dot(p.flatten(), M_p.flatten())
            if p_dot_Mp < 1e-12:
                break
            alpha = r_dot / p_dot_Mp
            x.add_(alpha * p)
            r_new = r - alpha * M_p
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            if r_new_dot < 1e-12:
                break
            beta_cg = r_new_dot / r_dot
            p = r_new + beta_cg * p
            r = r_new
            r_dot = r_new_dot
        return x

    # ── Noise schedule (logarithmic, high → low) ───────────────────
    sigma_start = 50.0
    sigma_end   = net.sigma_min          # typically 0.02
    num_levels  = 20
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ── Initialize auxiliary variables ─────────────────────────────
    x = mvue.clone()          # current estimate of the image
    z = mvue.clone()          # denoised variable (prior output)

    # ── HQS loop over decreasing noise levels ──────────────────────
    inner_iters_per_level = 4   # number of alternating updates per σ
    cg_iters = 10               # CG iterations for each sub‑problem

    for sigma in sigma_vals:
        beta = 1.0 / (sigma ** 2)
        sigma_t = torch.as_tensor(sigma, device=device)

        for _ in range(inner_iters_per_level):
            # Right‑hand side: b = A^H y + β z
            b = mvue + beta * z

            # Solve (A^H A + β I) x = b via CG
            x = cg_solve(b, x, beta, cg_iters)

            # Proximal (denoising) step
            with torch.no_grad():
                z = net(x, sigma_t)

    # ── Final data‑consistency refinement (no prior) ───────────────
    # Use a few gradient‑descent steps with a step size derived from
    # the Lipschitz constant of the data term.
    with torch.no_grad():
        # Lipschitz constant: L = 2 * max(∑_c |S_c|^2)
        maps = forward_op.maps          # complex, shape (1, C, 320, 320)
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()
        step = 0.5 / L_data

        # Start from the denoised image z
        x_refine = z.clone()
        for _ in range(12):
            grad = forward_op.gradient(x_refine, observation)
            x_refine.sub_(step * grad)

    return {'recon': x_refine}