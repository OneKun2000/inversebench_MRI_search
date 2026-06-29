import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    """
    Accelerated multi‑coil MRI reconstruction using Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser as image prior.

    Parameters
    ----------
    kwargs : dict
        Contains keys:
          - observation : torch.Tensor (1, 2, 320, 320)
          - forward_op  : MultiCoilMRI instance
          - mvue        : torch.Tensor (1, 2, 320, 320)
          - net         : EDM denoiser callable
          - device      : str, default "cuda:0"

    Returns
    -------
    dict with key 'recon' containing the reconstructed image tensor (1,2,320,320)
    """
    # Unpack inputs
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # 1. Coil support mask (region where coil sensitivity is non‑zero)
    #    Maps shape: (1, C, 320, 320) – complex valued
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support_mask = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # support_mask shape: (1, 1, 320, 320) – broadcastable to (1,2,320,320)

    # -------------------------------------------------------------------------
    # 2. Parameters
    # -------------------------------------------------------------------------
    num_iters = 28                     # total HQS iterations
    sigma_start = 30.0                 # initial noise level
    sigma_end = net.sigma_min          # ~0.02
    # geometric schedule for sigma
    sigma_schedule = torch.logspace(
        torch.log10(torch.tensor(sigma_start)),
        torch.log10(torch.tensor(sigma_end)),
        num_iters,
        device=device
    )

    # Pre‑compute the constant part of the right‑hand side: 2 * A^H y
    At_y = mvue                          # A^H y already provided
    rhs_const = 2.0 * At_y

    # Zero observation for the operator A^H A
    zero_obs = torch.zeros_like(observation)

    # -------------------------------------------------------------------------
    # 3. Conjugate Gradient solver for (2 A^H A + beta I) z = rhs
    # -------------------------------------------------------------------------
    def cg_solve(A_func, b, x0, max_iter=12, tol=1e-5):
        """Solve A_func(z) = b with initial guess x0."""
        x = x0.clone().contiguous()
        r = b - A_func(x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        if rs_old < tol:
            return x
        for _ in range(max_iter):
            Ap = A_func(p)
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            beta = rs_new / rs_old
            p = r + beta * p
            rs_old = rs_new
        return x

    # -------------------------------------------------------------------------
    # 4. Main HQS loop
    # -------------------------------------------------------------------------
    x = mvue.clone()               # current reconstruction (start from adjoint)

    for i in range(num_iters):
        sigma_i = sigma_schedule[i].item()
        beta_i = 1.0 / (sigma_i * sigma_i)   # data consistency weight

        # ---- Denoising step (proximal step for the prior) ----
        with torch.no_grad():
            v = net(x, torch.as_tensor(sigma_i, device=device))
            v = v * support_mask               # enforce coil support

        # ---- Data consistency step ----
        # Solve (2 A^H A + beta I) z = 2 A^H y + beta v
        rhs = rhs_const + beta_i * v

        def ATA_plus_beta(z):
            # forward_op.gradient(z, zero_obs) = 2 A^H A z
            return forward_op.gradient(z, zero_obs) + beta_i * z

        with torch.no_grad():
            z = cg_solve(ATA_plus_beta, rhs, x0=x, max_iter=10, tol=1e-5)
            z = z * support_mask

        # Update current estimate
        x = z

        # Optional: clamp to avoid extreme values (denoiser works on normalized scale)
        x = torch.clamp(x, -3.0, 3.0)

    # -------------------------------------------------------------------------
    # 5. Final reconstruction
    # -------------------------------------------------------------------------
    return {"recon": x}