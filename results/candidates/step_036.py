import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Plug‑and‑Play Half‑Quadratic
    Splitting (PnP‑HQS) with a conjugate‑gradient (CG) inner solver and a
    pretrained diffusion denoiser.

    The outer loop reduces a noise level σ (and thus increases the penalty weight
    β = 1/σ²) geometrically from a high starting value down to σ_min.  For each
    outer iteration the algorithm alternates between:

        1. A data‑consistency step that solves the quadratic subproblem
               min_x  ½‖Ax – y‖² + (β/2)‖x – z‖²
           using a few CG iterations (warm‑started from the previous x).

        2. A denoising step   z ← D(x, σ)   that enforces the learned prior.

    This scheme combines the stability of a classical variational framework with
    the power of a diffusion‑based image prior.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi‑coil k‑space data (used via forward_op).
    forward_op : MultiCoilMRI
        Forward encoding operator with methods forward, gradient, loss, mask, maps.
    mvue : torch.Tensor
        Zero‑filled adjoint Aᴴy, shape (1, 2, 320, 320), real/imag.
    net : callable
        Pretrained EDM denoiser D(x, σ), σ ∈ [σ_min, σ_max].
    device : str or torch.device
        Device on which all tensors reside (default "cuda:0").

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstructed image,
        shape (1, 2, 320, 320), real/imag.
    """
    # ---------------------------------------------------------------------
    # 1.  Extract inputs
    # ---------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ---------------------------------------------------------------------
    # 2.  Pre‑compute coil‑support mask
    # ---------------------------------------------------------------------
    maps = forward_op.maps                     # complex (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1,1,320,320)
    support = (maps_sq > 1e-8).float()                     # (1,1,320,320)
    support = support.expand(-1, 2, -1, -1)                # (1,2,320,320)

    # ---------------------------------------------------------------------
    # 3.  Helper: adjoint of the forward operator (A^H)
    # ---------------------------------------------------------------------
    def A_adjoint(kdata):
        """Return A^H (kdata)  (image‑space tensor, same shape as mvue)."""
        zero_img = torch.zeros(1, 2, 320, 320, device=device)
        # forward_op.gradient(img, obs) = 2·A^H(A img – obs)
        # At img = 0  →  –2·A^H(obs)   →  A^H(obs) = –grad/2
        grad = forward_op.gradient(zero_img, kdata)
        return -0.5 * grad

    # Pre‑compute the constant part of the CG rhs: A^H y
    AHy = A_adjoint(observation)   # (1,2,320,320)

    # ---------------------------------------------------------------------
    # 4.  Hyper‑parameters
    # ---------------------------------------------------------------------
    n_outer = 30                # number of outer (HQS) iterations
    n_cg = 12                   # CG iterations per outer step
    sigma_start = 0.5           # initial denoiser noise level
    sigma_end = net.sigma_min   # final noise level (≈0.02)

    # Geometric schedule for σ
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** t   # (n_outer,)

    # ---------------------------------------------------------------------
    # 5.  Initialisation
    # ---------------------------------------------------------------------
    x = mvue.clone()            # current data‑consistent estimate
    z = mvue.clone()            # current prior‑driven estimate
    # Apply initial denoising to the initialisation
    z = net(z, sigma_sched[0:1])
    z = torch.nan_to_num(z, nan=0.0)

    # ---------------------------------------------------------------------
    # 6.  Main reconstruction loop (PnP‑HQS)
    # ---------------------------------------------------------------------
    for i in range(n_outer):
        sigma_t = sigma_sched[i:i+1]          # (1,) tensor for net
        beta = 1.0 / (sigma_t.item() ** 2)    # penalty weight

        # ---- Data‑consistency subproblem: CG ----
        # Solve  (A^H A + β I) x = A^H y + β z
        rhs = AHy + beta * z   # right‑hand side
        x_cg = x.clone()       # warm start
        r = rhs - (A_adjoint(forward_op.forward(x_cg)) + beta * x_cg)
        p = r.clone()
        rsold = (r ** 2).sum()
        for _ in range(n_cg):
            # Hessian-vector product: H p = A^H(A p) + β p
            Ap = forward_op.forward(p)
            AHAp = A_adjoint(Ap)
            Hp = AHAp + beta * p
            alpha = rsold / ((Hp * p).sum() + 1e-16)
            x_cg = x_cg + alpha * p
            r = r - alpha * Hp
            rsnew = (r ** 2).sum()
            if rsnew.sqrt() < 1e-6 * (rhs.norm() + 1e-8):
                break
            p = r + (rsnew / (rsold + 1e-16)) * p
            rsold = rsnew
        x = x_cg

        # ---- Prior step: denoise ----
        with torch.no_grad():
            z = net(x, sigma_t)
            z = torch.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0)

        # ---- Enforce coil support (outside the coils there is no information) ----
        z = z * support

    # ---------------------------------------------------------------------
    # 7.  Final reconstruction
    # ---------------------------------------------------------------------
    # Return the data‑consistent estimate x after the last outer iteration,
    # masked to the coil support.
    recon = x * support
    return {"recon": recon}