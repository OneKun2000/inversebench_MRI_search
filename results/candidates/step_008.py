import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a plug‑and‑play (PnP) gradient‑descent
    algorithm with a pretrained diffusion denoiser.

    The algorithm alternates between:
      1. A denoising step that applies the diffusion prior (EDM denoiser) at a progressively
         decreasing noise level σ.
      2. Data‑consistency steps that perform gradient descent on the quadratic term
         ‖A(x) – y‖² (the data‑fidelity loss).

    The noise level is geometrically reduced from σ_max down to σ_min, allowing the
    reconstruction to evolve from coarse, smooth features to fine details. This simple
    approach avoids solving large linear systems and has been designed to be numerically
    stable.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi‑coil k‑space measurements, shape (1, C, H, W, comp?) – but used
        only through `forward_op`.
    forward_op : MultiCoilMRI
        Forward encoding operator (provides `forward`, `gradient`, `loss`, `mask`, `maps`).
    mvue : torch.Tensor
        Zero‑filled adjoint estimate Aᴴy, shape (1, 2, 320, 320).
    net : callable
        Pretrained diffusion denoiser (EDM‑preconditioned), callable as net(x, σ).
    device : torch.device
        Device on which all tensors reside (default: "cuda:0").

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstructed image,
        shape (1, 2, 320, 320), real/imaginary split.
    """
    # 1. Extract input arguments
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # 2. Pre‑compute coil‑sensitivity support mask
    maps = forward_op.maps                 # complex, shape (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)      # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()                         # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)                    # (1, 2, 320, 320)

    # 3. Algorithm hyper‑parameters
    N_outer = 20               # number of outer PnP iterations
    inner_steps = 3            # data‑consistency gradient steps per outer iteration
    sigma_max = 1.0            # starting noise level (≤ net.sigma_max, which is ~100)
    sigma_min = net.sigma_min  # ≈ 0.02
    base_eta = 0.1             # step size for gradient descent on data term

    # 4. Geometric noise schedule
    t = torch.linspace(0.0, 1.0, N_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # shape (N_outer,)

    # 5. Main reconstruction loop (all inside torch.no_grad() for efficiency)
    x = mvue.clone()
    with torch.no_grad():
        for i in range(N_outer):
            # ----- Denoising step (prior) -----
            sigma_t = sigma_sched[i:i + 1]          # shape (1,) tensor
            x = net(x, sigma_t)                     # apply denoiser
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)

            # ----- Data‑consistency steps (gradient descent) -----
            for _ in range(inner_steps):
                grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax – y)
                # Clip gradient to avoid extreme updates
                grad = torch.clamp(grad, -1e3, 1e3)
                x = x - base_eta * grad
                x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)

    # 6. Apply support mask (outside the coil sensitivity region the image is unconstrained)
    recon = x * support

    return {"recon": recon}