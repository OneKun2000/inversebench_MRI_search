import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a diffusion‑based iterative
    refinement (DPS‑inspired) algorithm.

    The algorithm iteratively applies the pretrained denoiser (net) at decreasing
    noise levels σ, interleaved with a data‑consistency gradient step. This
    approximates conditional posterior sampling under the diffusion prior.

    The reconstruction starts from the zero‑filled adjoint (mvue) and refines it
    over 50 steps of geometrically decreasing σ from 0.5 down to σ_min.
    A support mask (where coil sensitivity maps are non‑zero) is enforced at each
    iteration to constrain the solution.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi‑coil k‑space data y (used via forward_op).
    forward_op : MultiCoilMRI
        Forward encoding operator with methods forward, gradient, mask, maps.
    mvue : torch.Tensor
        Zero‑filled adjoint Aᴴy, shape (1,2,320,320), real/imag.
    net : callable
        Pretrained diffusion denoiser D(x, σ), σ in [σ_min, σ_max].
    device : str or torch.device
        Device on which all tensors reside.

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstructed image,
        shape (1,2,320,320), real/imag.
    """
    # --- Extract arguments ---
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # --- Precompute coil support mask ---
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1,1,320,320)
    support = (maps_sq > 1e-8).float().expand(-1, 2, -1, -1)   # (1,2,320,320)

    # --- Hyper‑parameters ---
    n_steps = 50                # number of DPS‑like iterations
    sigma_max = 0.5             # starting noise level (matches sigma_data)
    sigma_min = net.sigma_min   # ≈ 0.02
    step_factor = 0.1           # scaling factor for step size = step_factor * σ²

    # Geometric noise schedule (decreasing)
    t = torch.linspace(0.0, 1.0, n_steps, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t  # (n_steps,)

    # --- Main reconstruction loop ---
    x = mvue.clone()            # initialise with zero‑filled adjoint

    for i in range(n_steps):
        sigma_t = sigma_sched[i:i+1]   # (1,) tensor for denoiser

        # 1. Denoising step (apply prior)
        with torch.no_grad():
            x_den = net(x, sigma_t)          # D(x, σ)
            # Clamp to avoid extreme values that could cause NaNs
            x_den = torch.clamp(x_den, -10.0, 10.0)

        # 2. Data‑consistency gradient step
        grad = forward_op.gradient(x_den, observation)   # 2·Aᴴ(A x_den - y)
        # Scale step size according to current noise level
        step_size = step_factor * (sigma_t.item() ** 2)
        x = x_den - step_size * grad

        # Clamp again for numerical safety
        x = torch.clamp(x, -10.0, 10.0)

        # 3. Enforce coil support (zero outside region covered by coils)
        x = x * support

    # --- Optional final refinement: a few data‑consistency steps ---
    # Use a small fixed step size without denoising to fine‑tune
    refine_steps = 5
    refine_lr = 0.02
    with torch.no_grad():
        for _ in range(refine_steps):
            grad = forward_op.gradient(x, observation)
            x = x - refine_lr * grad
            x = torch.clamp(x, -10.0, 10.0)
            x = x * support

    return {"recon": x}