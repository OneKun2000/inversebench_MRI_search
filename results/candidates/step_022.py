import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser and preconditioned conjugate gradient (PCG)
    for the data‑consistency subproblem.

    The algorithm alternates between:
      1. Denoising with the diffusion prior at a geometrically decreasing noise level σ.
      2. Solving the quadratic data‑consistency subproblem min_x ‖A(x)–y‖² + β‖x–z‖²
         via PCG with a diagonal preconditioner derived from the coil sensitivity maps.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi‑coil k‑space data y.
    forward_op : MultiCoilMRI
        Forward encoding operator.
    mvue : torch.Tensor
        Zero‑filled adjoint estimate Aᴴy, shape (1,2,320,320).
    net : callable
        Pretrained EDM denoiser D(x, σ) with σ in [σ_min, σ_max].
    device : str (optional, default "cuda:0")
        Device identifier.

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstructed image,
        shape (1,2,320,320) on the specified device.
    """
    # ---- Extract arguments ----
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", "cuda:0")

    # ---- Precompute coil support and diagonal preconditioner ----
    maps = forward_op.maps                       # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1, 1, 320, 320)

    # Support mask (region where coil maps are non‑zero)
    support = (maps_sq > 1e-8).float()           # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)     # (1, 2, 320, 320)

    # Sampling mask (convert to float if boolean)
    mask = forward_op.mask
    if mask.dtype == torch.bool:
        mask = mask.float()
    mean_mask = mask.mean().item()               # average sampling rate

    # Diagonal approximation of AᵴA (see description)
    diag_approx = mean_mask * maps_sq            # (1, 1, 320, 320)

    # ---- HQS hyper‑parameters ----
    n_outer = 20                                 # number of outer HQS iterations
    n_cg = 10                                    # PCG iterations per subproblem
    sigma_max = 0.5                              # starting noise level (≤ σ_data)
    sigma_min = net.sigma_min                    # ≈ 0.02

    # Geometric schedule
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_outer,)
    sigma_sched = torch.clamp(sigma_sched, min=sigma_min, max=sigma_max)

    # ---- Helper: operator (AᵴA + β I) ----
    #   We reuse the gradient of the data‑consistency loss:
    #     forward_op.gradient(x, y) = 2 Aᵴ (A(x) - y)
    #   Hence AᵴA(x) = gradient(x, zeros) / 2
    zeros = torch.zeros_like(observation)

    def A_HA_plus_beta(x, beta):
        grad = forward_op.gradient(x, zeros)    # 2 AᵴA(x)
        return grad / 2.0 + beta * x

    # ---- Main loop ----
    x = mvue.clone()                             # initialisation

    for i in range(n_outer):
        sigma_t = sigma_sched[i:i+1]             # shape (1,) for denoiser
        beta_val = (1.0 / sigma_sched[i] ** 2).item()

        # 1. Denoising step (prior)
        with torch.no_grad():
            z = net(x, sigma_t)                  # D(x, σ)

        # 2. Data‑consistency subproblem: (AᵴA + β I) x = Aᵴy + β z
        b = mvue + beta_val * z                  # right‑hand side

        # ---- Preconditioned conjugate gradient (PCG) ----
        # Diagonal preconditioner: diag = diag_approx + β
        precond = 1.0 / (diag_approx + beta_val)   # (1, 1, 320, 320)
        # Expand to match x's (1,2,320,320) shape
        precond = precond.expand(-1, 2, -1, -1)    # (1, 2, 320, 320)

        # PCG initialisation
        r = b - A_HA_plus_beta(x, beta_val)
        z_pcg = precond * r
        p = z_pcg.clone()
        rz = torch.sum(r * z_pcg).item()

        # CG iterations
        for it in range(n_cg):
            Ap = A_HA_plus_beta(p, beta_val)
            pAp = torch.sum(p * Ap).item()
            if pAp < 1e-12:
                break
            alpha = rz / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap

            # Check residual norm (optional early break)
            if torch.norm(r_new).item() < 1e-6:
                break

            z_new = precond * r_new
            rz_new = torch.sum(r_new * z_new).item()
            if rz_new < 1e-12:
                break
            beta_cg = rz_new / rz
            p = z_new + beta_cg * p
            r = r_new
            z_pcg = z_new
            rz = rz_new

    # ---- Final denoising with smallest σ to clean up ----
    with torch.no_grad():
        x = net(x, sigma_sched[-1:])   # D(x, σ_min)

    # ---- Apply support mask ----
    recon = x * support

    return {"recon": recon}