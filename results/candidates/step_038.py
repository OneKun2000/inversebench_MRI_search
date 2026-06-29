import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using half‑quadratic splitting (HQS)
    with a pretrained diffusion denoiser as the proximal operator.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move tensors and set network to eval mode ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Hyperparameters ----
    num_sigma = 30                     # number of HQS steps (sigma levels)
    cg_iters = 15                      # CG iterations per x‑subproblem
    cg_tol = 1e-5                     # relative tolerance for CG
    final_gd_iters = 10               # final gradient‑descent steps
    sigma_max = net.sigma_max          # approx 100
    sigma_min = net.sigma_min          # approx 0.02
    clip_val = 3.0                     # safe clipping magnitude

    # ---- Logarithmic sigma schedule (descending) ----
    sigma_vals = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        num_sigma,
        device=device
    ).tolist()

    # ---- Helper: conjugate gradient for (A^H A + beta I) x = b ----
    def cg_solve(beta, b, x_init, extra_grad_fn=None):
        """
        Solve (A^H A + beta*I) x = b, where A^H A x = 0.5 * gradient(x, zeros).
        b is given as a tensor of shape (1,2,320,320).
        """
        zeros_obs = torch.zeros_like(observation)
        def AHA(v):
            return 0.5 * forward_op.gradient(v, zeros_obs)

        x = x_init.contiguous()
        residual = b - (AHA(x) + beta * x)
        p = residual.clone()
        r_dot = torch.dot(residual.ravel(), residual.ravel())
        if r_dot < 1e-12:
            return x

        for _ in range(cg_iters):
            Ap = AHA(p) + beta * p
            pAp = torch.dot(p.ravel(), Ap.ravel())
            if pAp <= 0:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            residual = residual - alpha * Ap
            r_new_dot = torch.dot(residual.ravel(), residual.ravel())
            if r_new_dot < cg_tol * r_dot:
                break
            beta_cg = r_new_dot / r_dot
            p = residual + beta_cg * p
            r_dot = r_new_dot
        return x

    # ---- Initialise variables ----
    # Start with the zero‑filled adjoint estimate
    x = mvue.clone()
    v = mvue.clone()   # auxiliary variable (denoised image)

    # ---- Main HQS loop: decreasing sigma ----
    for sigma in sigma_vals:
        beta = 1.0 / (sigma ** 2)     # penalty weight (HQS)

        # Data‑consistency subproblem: solve (A^H A + beta I) x = A^H y + beta * v
        b = -0.5 * forward_op.gradient(torch.zeros_like(x), observation) + beta * v
        x = cg_solve(beta, b, x)

        # Denoising (proximal) step: v = D(x, sigma)
        with torch.no_grad():
            sigma_t = torch.as_tensor(sigma, device=device)
            v = net(x, sigma_t)
            # Clipping to stabilize (image values typically within [-2,2])
            v.clamp_(-clip_val, clip_val)

    # ---- Final data‑consistency refinement (light gradient descent) ----
    with torch.no_grad():
        for _ in range(final_gd_iters):
            grad = forward_op.gradient(x, observation)
            # Adaptive step size (based on ratio of norms)
            step = 1e-2 * (x.norm() / (grad.norm() + 1e-10))
            x = x - step * grad
            # Optional small clipping
            x.clamp_(-clip_val, clip_val)

    return {'recon': x}