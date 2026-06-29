import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using projected gradient descent
    with a pretrained diffusion denoiser (EDM) as image prior.

    Returns
    -------
    dict with key 'recon' containing the reconstructed image (1,2,320,320).
    """
    # Unpack inputs
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # 1. Coil support mask (region where sensitivity is non‑zero)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # support shape: (1,1,320,320) – broadcastable to (1,2,320,320)

    # -------------------------------------------------------------------------
    # 2. Parameters
    # -------------------------------------------------------------------------
    num_iter      = 20                     # main loop iterations
    sigma_start   = 30.0                   # initial denoiser noise level
    sigma_end     = net.sigma_min          # ~0.02
    sigma_schedule = torch.logspace(
        torch.log10(torch.tensor(sigma_start)),
        torch.log10(torch.tensor(sigma_end)),
        num_iter,
        device=device
    )
    lr = 0.01                              # gradient descent step size

    # -------------------------------------------------------------------------
    # 3. Main iterative reconstruction
    # -------------------------------------------------------------------------
    x = mvue.clone()                       # start from the zero‑filled adjoint

    for sigma in sigma_schedule:
        sigma_val = sigma.item()

        # ---- Data consistency step (gradient descent) ----
        with torch.no_grad():
            grad = forward_op.gradient(x, observation)   # shape (1,2,320,320)
            x = x - lr * grad

            # ---- Denoising step (learned prior) ----
            x = net(x, torch.as_tensor(sigma_val, device=device))

            # ---- Enforce coil support ----
            x = x * support

            # ---- Clamp to prevent extreme values (denoiser expects normalized scale) ----
            x = torch.clamp(x, -3.0, 3.0)

    # -------------------------------------------------------------------------
    # 4. Final refinement – a few extra gradient steps without denoising
    # -------------------------------------------------------------------------
    with torch.no_grad():
        for _ in range(5):
            grad = forward_op.gradient(x, observation)
            x = x - 0.01 * grad

    # -------------------------------------------------------------------------
    # 5. Return result
    # -------------------------------------------------------------------------
    return {"recon": x}