import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction via iterative denoising with
    measurement projection (a deterministic diffusion-based posterior sampler).
    Uses the pretrained EDM denoiser as a strong image prior and enforces data
    consistency by replacing measured k-space lines of the denoised estimate.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Precompute Lipschitz constant for final refinement ----
    maps = forward_op.maps                     # complex (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()     # Lipschitz constant of gradient of ||A(x)||^2
    step_final = 0.5 / L_data                         # safe step size for gradient descent

    # ---- Helper: measurement projection (data consistency step) ----
    # Given a real/imag image x_ri of shape (1,2,320,320), enforce that
    # A(x) matches the observed k-space on the sampling mask.
    def project_onto_measurements(x_ri):
        # Forward operator to get multi-coil k-space (complex)
        kspace = forward_op.forward(x_ri)               # (1, C, 320, 320) complex
        # Replace measured positions with true observations
        kspace_corrected = kspace * (1 - forward_op.mask) + observation * forward_op.mask
        # Adjoint operator (A^H): combine coils and inverse FFT
        img_complex_adj = (forward_op.maps.conj() * forward_op.ifft(kspace_corrected)
                           ).sum(dim=1, keepdim=False)   # (1, 320, 320) complex
        # Convert back to real/imag channels
        x_proj = torch.stack((img_complex_adj.real, img_complex_adj.imag), dim=1)
        return x_proj

    # ---- Diffusion schedule (EDM polynomial, decreasing σ) ----
    sigma_max = net.sigma_max   # ~100
    sigma_min = net.sigma_min   # ~0.02
    rho = 7.0
    N_steps = 12               # number of outer sigma levels
    # σ_i = ( σ_max^{1/ρ} + (i/(N-1))*(σ_min^{1/ρ} - σ_max^{1/ρ}) )^ρ
    t = torch.linspace(sigma_max**(1/rho), sigma_min**(1/rho), N_steps, device=device)
    sigma_vals = t ** rho

    inner_iters = 2            # denoise‑project cycles per σ level

    # ---- Initialisation: strong denoising of the zero‑filled adjoint ----
    with torch.no_grad():
        # Remove strong aliasing with a high noise level
        x = net(mvue, torch.as_tensor(sigma_vals[0].item(), device=device))

        # ---- Main loop over decreasing σ ----
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma.item(), device=device)

            for _ in range(inner_iters):
                # 1. Denoising step (prior)
                x = net(x, sigma_t)
                # 2. Measurement projection (data consistency)
                x = project_onto_measurements(x)

        # ---- Final data‑consistency refinement (gradient descent) ----
        for _ in range(12):
            grad = forward_op.gradient(x, observation)
            x = x - step_final * grad

    return {'recon': x}