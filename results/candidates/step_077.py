import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract inputs and device
    # ------------------------------------------------------------------
    observation = kwargs["observation"]         # complex tensor (1, C, 320, 320)
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]                       # (1, 2, 320, 320) real/imag
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ------------------------------------------------------------------
    # 2. Precompute coil‑sensitivity support mask
    #    (outside this region the image is not constrained by measurements)
    # ------------------------------------------------------------------
    maps = forward_op.maps                      # (1, C, 320, 320) complex
    maps_power = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_power > 1e-8).float()                     # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)                  # (1, 2, 320, 320)

    # Binary sampling mask
    mask = forward_op.mask                      # (1, C, 320, 320) float / bool
    if mask.dtype != torch.float32:
        mask = mask.float()

    # ------------------------------------------------------------------
    # 3. Data‑consistency projection using the measurement operator
    #    Given an image x (real/imag), compute:
    #      k_c = FFT(x · maps_c)          for all coils c
    #      k_c_new = observation_c where mask=1, else k_c
    #      x_proj = Σ_c (maps_c̅ · IFFT(k_c_new))
    #    This yields an image that matches the measured data exactly
    #    on the sampled k‑space locations.
    # ------------------------------------------------------------------
    def project_data_consistency(x):
        """
        x : (1, 2, 320, 320) real/imag tensor
        returns : (1, 2, 320, 320) real/imag tensor after projection
        """
        # Convert to complex (1, 320, 320)
        x_complex = torch.complex(x[:, 0], x[:, 1])

        # Forward through coils: expand to (1, C, 320, 320) and multiply by maps
        x_coils = x_complex.unsqueeze(1) * maps   # broadcasting, (1, C, 320, 320)

        # Multi‑coil k‑space
        kspace = forward_op.fft(x_coils)          # (1, C, 320, 320) complex

        # Replace measured points with the observation
        kspace_new = torch.where(mask > 0.5, observation, kspace)

        # Inverse FFT
        coil_imgs = forward_op.ifft(kspace_new)   # (1, C, 320, 320) complex

        # Adjoint (coil combination): sum (conj(maps) * coil_imgs) over coils
        img_complex = (maps.conj() * coil_imgs).sum(dim=1)  # (1, 320, 320)

        # Convert back to real/imag channels
        real = img_complex.real.unsqueeze(1)
        imag = img_complex.imag.unsqueeze(1)
        return torch.cat([real, imag], dim=1)

    # ------------------------------------------------------------------
    # 4. Noise schedule (geometric from sigma_max down to sigma_min)
    # ------------------------------------------------------------------
    sigma_max = 40.0                     # strong denoising at start
    sigma_min = net.sigma_min            # ~0.02
    n_outer = 60                         # number of projection‑denoise cycles
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # decreasing

    # ------------------------------------------------------------------
    # 5. Main reconstruction loop
    # ------------------------------------------------------------------
    x = mvue.clone()                     # initialise with zero‑filled adjoint
    with torch.no_grad():
        for sigma in sigma_sched:
            # ---- Step A: enforce data consistency ----
            x = project_data_consistency(x)
            x = x * support              # zero outside coil support

            # ---- Step B: denoise with the learned prior ----
            # The denoiser expects a noise level sigma (it returns E[x | x + sigma*eps])
            x = net(x, sigma.unsqueeze(0))
            x = torch.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x * support

        # ---- Final refinement: a few gradient‑descent steps on data term ----
        # (no denoising, small step size to adjust fine details)
        step_size = 0.03
        for _ in range(20):
            grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax – y)
            grad = torch.nan_to_num(grad, nan=0.0)
            x = x - step_size * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x * support

        # Ensure final image satisfies data consistency as closely as possible
        x = project_data_consistency(x)
        x = x * support

    return {"recon": x}