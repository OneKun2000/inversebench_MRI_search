import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via iterative gradient descent
    with a pretrained diffusion denoiser as image prior.  The algorithm uses
    a descending noise schedule, normalises the data‑consistency gradient,
    enforces the coil sensitivity support, and clips to a stable dynamic range.
    """
    # -------------------------------------------------------------------------
    # Unpack inputs
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # Coil support mask (region where coil maps are non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps               # (1, C, 320, 320) complex
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # support shape: (1,1,320,320) – broadcastable to (1,2,320,320)

    # -------------------------------------------------------------------------
    # Parameters
    # -------------------------------------------------------------------------
    num_sigma = 12                                # number of noise levels
    inner_iters = 4                               # DC steps per sigma level
    lr = 0.15                                     # base step size (after normalisation)
    sigma_min = net.sigma_min                     # ~0.02
    sigma_max = net.sigma_max                     # ~100

    # Log‑spaced schedule from sigma_max down to sigma_min
    sigma_schedule = torch.logspace(
        torch.log10(torch.tensor(sigma_max, device=device)),
        torch.log10(torch.tensor(sigma_min, device=device)),
        num_sigma,
        device=device
    )

    # Dynamic clipping range based on the zero‑filled adjoint
    mvue_mean = mvue.mean().item()
    mvue_std  = mvue.std(dim=(1,2,3), keepdim=True).mean().item()
    clip_low  = mvue_mean - 5.0 * mvue_std
    clip_high = mvue_mean + 5.0 * mvue_std

    # Initial reconstruction
    x = mvue.clone()

    # -------------------------------------------------------------------------
    # Main reconstruction loop
    # -------------------------------------------------------------------------
    for sigma_val in sigma_schedule:
        sigma_tensor = sigma_val.view(1,1,1,1)   # shape (1,1,1,1) for broadcasting

        for _ in range(inner_iters):
            # -- Data consistency gradient step (normalised) --
            with torch.no_grad():
                grad = forward_op.gradient(x, observation)   # (1,2,320,320)

                # Normalise gradient by its spatial L2 norm (to stabilise step size)
                grad_norm = grad.norm(dim=(1,2,3), keepdim=True)   # (1,1,1,1)
                grad_norm = torch.where(grad_norm > 1e-12,
                                        grad_norm,
                                        torch.ones_like(grad_norm))
                grad_normalised = grad / grad_norm

                x = x - lr * grad_normalised

            # -- Denoising (learned prior) --
            with torch.no_grad():
                x = net(x, sigma_tensor)

            # -- Enforce coil support --
            x = x * support

            # -- Clamp to the pre‑computed range --
            x = torch.clamp(x, clip_low, clip_high)

    # -------------------------------------------------------------------------
    # Final refinement: a few pure data‑consistency steps (no denoising)
    # -------------------------------------------------------------------------
    final_iters = 5
    for _ in range(final_iters):
        with torch.no_grad():
            grad = forward_op.gradient(x, observation)
            grad_norm = grad.norm(dim=(1,2,3), keepdim=True)
            grad_norm = torch.where(grad_norm > 1e-12,
                                    grad_norm,
                                    torch.ones_like(grad_norm))
            grad_normalised = grad / grad_norm
            x = x - 0.1 * grad_normalised

    # -------------------------------------------------------------------------
    # Return result
    # -------------------------------------------------------------------------
    return {"recon": x}