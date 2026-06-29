import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser. The method alternates between a data‑consistency
    update (solved by conjugate gradient) and a denoising step with a carefully tuned
    noise schedule. A final gradient‑descent refinement ensures tight data agreement.
    """
    # ---- Unpack inputs ----------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move everything to device and freeze the network -----------------------------
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Hyperparameters --------------------------------------------------------------
    sigma_start  = float(net.sigma_max) * 0.95   # start close to maximum
    sigma_end    = max(float(net.sigma_min), 0.02) * 1.1   # slightly above sigma_min
    num_levels   = 15                                  # number of sigma levels
    rho_factor   = 0.5                                  # weight of the prior term
    cg_iters     = 12                                   # CG iterations per x‑update
    refine_iters = 20                                   # final data‑consistency steps
    refine_step  = 0.01                                 # base step size for refinement

    # ---- Sigma schedule (logarithmic) ------------------------------------------------
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- Pre‑compute constant part of the right‑hand side: A^H y --------------------
    zeros_img = torch.zeros_like(mvue)
    # gradient(zeros, y) = -2 A^H y  →  A^H y = -0.5 * gradient
    Aty = -0.5 * forward_op.gradient(zeros_img, observation)

    # ---- Operator for CG: A^H A (compute via gradient) ------------------------------
    zeros_obs = torch.zeros_like(observation)
    def AHA(v):
        """Return A^H A v = 0.5 * gradient(v, zeros_obs)."""
        return 0.5 * forward_op.gradient(v, zeros_obs)

    # ---- Initialisation: mild denoising of the zero‑filled estimate -----------------
    with torch.no_grad():
        # Start with a moderately denoised version to reduce strong aliasing
        sigma_init = torch.as_tensor(sigma_start * 0.8, device=device)
        x = net(mvue, sigma_init)          # (1,2,320,320)
    z = x.clone()                           # auxiliary variable

    # ---- Helper: conjugate gradient -------------------------------------------------
    def cg_solve(b, x0, rho):
        """Solve (A^H A + rho I) x = b with warm start."""
        x = x0.clone()
        r = b - (AHA(x) + rho * x)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        if r_dot < 1e-14:
            return x
        for _ in range(cg_iters):
            Ap = AHA(p) + rho * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp < 1e-14:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            if r_new_dot < 1e-14:
                break
            beta = r_new_dot / r_dot
            p = r_new + beta * p
            r = r_new
            r_dot = r_new_dot
        return x

    # ---- Main HQS loop over noise levels --------------------------------------------
    for sigma in sigma_vals:
        rho = rho_factor / (sigma ** 2)          # coupling strength for this level

        # x‑subproblem: (A^H A + rho I) x = A^H y + rho * z
        b = Aty + rho * z
        x = cg_solve(b, x, rho)

        # v‑subproblem: denoising with current noise level
        with torch.no_grad():
            sigma_t = torch.as_tensor(sigma, device=device)
            z = net(x, sigma_t)

        # (No dual update needed in HQS; z carries the prior information)

    # ---- Final data‑consistency refinement (gradient descent on data term) ----------
    with torch.no_grad():
        for _ in range(refine_iters):
            grad = forward_op.gradient(x, observation)
            # Adaptive step size based on gradient norm
            gnorm = grad.flatten().norm()
            if gnorm > 1e-8:
                step = refine_step * (x.flatten().norm() / (gnorm + 1e-8))
            else:
                step = refine_step
            x = x - step * grad

    return {'recon': x}