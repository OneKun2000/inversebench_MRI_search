import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser. The algorithm iterates over a logarithmic
    schedule of noise levels, solving a data‑consistency subproblem with conjugate
    gradient and applying the denoiser as the proximal operator. A final gradient‑
    descent step refines the result.
    """
    # ------------------------------------------------------------------------
    # 1. Unpack inputs
    # ------------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Move everything to the target device
    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------------
    # 2. Pre‑compute the adjoint of the measurements once
    #    A^H y = -0.5 * gradient(0, observation)
    # ------------------------------------------------------------------------
    zeros = torch.zeros_like(mvue)
    Ahy = -0.5 * forward_op.gradient(zeros, observation)

    # ------------------------------------------------------------------------
    # 3. HQS hyper‑parameters
    # ------------------------------------------------------------------------
    sigma_min = max(net.sigma_min, 0.02)      # 0.02
    sigma_max = 10.0                          # start from moderate level
    num_levels = 40                           # number of sigma steps
    cg_max_iter = 10                          # CG iterations per level
    cg_tol = 1e-5                            # relative CG tolerance
    final_gd_steps = 50                       # final gradient descent steps
    clip_val = 3.0                            # safe clipping range

    # ------------------------------------------------------------------------
    # 4. Logarithmic sigma schedule (descending)
    # ------------------------------------------------------------------------
    sigma_vals = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        num_levels,
        device=device
    ).tolist()

    # ------------------------------------------------------------------------
    # 5. CG solver for the linear subproblem
    #    Solve  (A^H A + beta*I) x = b
    #    where  A^H A x = 0.5 * gradient(x, zeros)
    # ------------------------------------------------------------------------
    def cg_solve(AHA, b, x0, beta, max_iter, tol):
        x = x0.contiguous()
        r = b - (AHA(x) + beta * x)
        p = r.clone()
        r_dot = torch.dot(r.view(-1), r.view(-1))
        if r_dot < 1e-12:
            return x
        for _ in range(max_iter):
            Ap = AHA(p) + beta * p
            pAp = torch.dot(p.view(-1), Ap.view(-1))
            if pAp <= 0:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            r_new_dot = torch.dot(r.view(-1), r.view(-1))
            if r_new_dot < tol * r_dot:
                break
            beta_cg = r_new_dot / r_dot
            p = r + beta_cg * p
            r_dot = r_new_dot
        return x

    # ------------------------------------------------------------------------
    # 6. Main HQS loop
    # ------------------------------------------------------------------------
    x = mvue.clone()
    v = mvue.clone()        # auxiliary variable (denoised estimate)

    for sigma in sigma_vals:
        beta = 1.0 / (sigma * sigma)

        # Right‑hand side:  b = A^H y + beta * v
        b = Ahy + beta * v

        # Data‑consistency subproblem: (A^H A + beta I) x = b
        def AHA(x_in):
            return 0.5 * forward_op.gradient(x_in, zeros)
        x = cg_solve(AHA, b, x, beta, cg_max_iter, cg_tol)

        # Denoising (proximal) step:  v = D(x, sigma)
        with torch.no_grad():
            sigma_t = torch.as_tensor(sigma, device=device)
            v = net(x, sigma_t)
            v = torch.clamp(v, -clip_val, clip_val)

    # ------------------------------------------------------------------------
    # 7. Final data‑consistency refinement (gradient descent)
    # ------------------------------------------------------------------------
    with torch.no_grad():
        for _ in range(final_gd_steps):
            grad = forward_op.gradient(x, observation)
            step = 1e-2 * (x.norm() / (grad.norm() + 1e-10))
            x = x - step * grad
            x = torch.clamp(x, -clip_val, clip_val)

    return {'recon': x}