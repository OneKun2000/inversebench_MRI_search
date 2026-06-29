import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Plug‑and‑Play ADMM with a
    pretrained diffusion denoiser as the proximal operator.

    The algorithm splits the reconstruction into a data‑consistency subproblem
    solved by conjugate gradient (CG) and a denoising subproblem that calls the
    provided EDM denoiser at a decreasing noise schedule. The dual variable
    enforces agreement between the two subproblems. A final data‑consistency
    refinement sharpens the result.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi‑coil k‑space measurements, shape (1, C, H, W, 2?) – 
        used only through `forward_op`.
    forward_op : MultiCoilMRI
        Forward encoding operator.
    mvue : torch.Tensor
        Zero‑filled adjoint estimate Aᴴy, shape (1, 2, 320, 320).
    net : callable
        Pretrained diffusion denoiser D(x, σ).
    device : torch.device
        Device (default: "cuda:0").

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstructed image,
        shape (1, 2, 320, 320).
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask (outside which the image is not constrained)
    maps = forward_op.maps                           # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                     # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)                # (1, 2, 320, 320)

    # zero observation for computing AᴴA term
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 2. ADMM hyper‑parameters
    # ------------------------------------------------------------------
    n_admm = 30                 # number of ADMM iterations
    cg_iters = 8                # CG iterations per data‑consistency solve
    rho = 0.5                   # augmented Lagrangian penalty
    sigma_max = 0.5             # initial denoiser noise level (sigma_data)
    sigma_min = net.sigma_min   # ~0.02

    # Geometric schedule for denoiser noise level
    t = torch.linspace(0.0, 1.0, n_admm, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_admm,)

    # ------------------------------------------------------------------
    # 3. ADMM initialisation
    # ------------------------------------------------------------------
    x = mvue.clone()            # primal variable (image)
    z = mvue.clone()            # auxiliary variable (denoised image)
    u = torch.zeros_like(x)     # scaled dual variable

    # ------------------------------------------------------------------
    # 4. Helper: conjugate gradient solver for H = AᴴA + ρI
    # ------------------------------------------------------------------
    def cg_solve(b, n_iter=cg_iters):
        """
        Solve (AᴴA + ρI) v = b for v using conjugate gradient.
        The operator AᴴA can be applied via forward_op:
        AᴴA(v) = 0.5 * forward_op.gradient(v, zero_obs).
        """
        v = b.clone()               # initial guess (works well with warm‑start)
        r = b - (0.5 * forward_op.gradient(v, zero_obs) + rho * v)
        p = r.clone()
        rsq = r.pow(2).sum()

        for _ in range(n_iter):
            # Apply H to p
            Ap = 0.5 * forward_op.gradient(p, zero_obs) + rho * p
            alpha = rsq / (p * Ap).sum()
            v = v + alpha * p
            r = r - alpha * Ap
            rsq_new = r.pow(2).sum()
            if rsq_new < 1e-10:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return v

    # ------------------------------------------------------------------
    # 5. ADMM loop (all inside torch.no_grad() for efficiency)
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(n_admm):
            sigma_t = sigma_sched[i:i+1]   # (1,) tensor

            # ---- Data‑consistency subproblem (x update) ----
            # Right‑hand side: mvue + ρ*(z - u)
            rhs = mvue + rho * (z - u)
            x = cg_solve(rhs)

            # ---- Denoising subproblem (z update) ----
            # z = D(x + u, σ_t)
            v = x + u
            z = net(v, sigma_t)
            z = torch.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0)

            # ---- Dual update ----
            u = u + (x - z)

            # ---- Apply support (helps stability) ----
            x = x * support
            z = z * support

        # ---- Final data‑consistency refinement (no denoising) ----
        # A few gradient descent steps on the data term to fine‑tune
        refine_lr = 0.01
        for _ in range(10):
            grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax–y)
            grad = torch.clamp(grad, -1e3, 1e3)
            x = x - refine_lr * grad
            x = x * support
            x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)

    recon = x * support
    return {"recon": recon}