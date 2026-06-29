import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Half‑Quadratic Splitting (HQS)
    with an exact closed‑form data subproblem using the FFT realisation of A^H A.
    """
    # ── Unpack inputs ──────────────────────────────────────────────────
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ── Precomputation ─────────────────────────────────────────────────
    # Sensitivity square sum (image domain diagonal of A^H A)
    maps = forward_op.maps                                  # complex (1, C, 320, 320)
    sens_sq_sum = (maps.abs() ** 2).sum(dim=1)              # (1, 320, 320)

    # Its FFT gives the eigenvalues of A^H A (convolution kernel)
    # Convert to complex (imaginary part = 0)
    sens_complex = torch.complex(sens_sq_sum, torch.zeros_like(sens_sq_sum))
    lambda_fft = forward_op.fft(sens_complex)               # (1, 320, 320) complex

    # Lipschitz constant for gradient steps (used in final refinement)
    L_data = 2.0 * sens_sq_sum.amax().item()
    step_final = 0.5 / L_data

    # Adjoint of measurement (A^H y) as complex
    mvue_complex = torch.view_as_complex(mvue.permute(0, 2, 3, 1).contiguous())   # (1, 320, 320) complex

    # ── Helper: convert between real/imag channels and complex tensor ──
    def to_complex(x_real_imag):
        # x: (1,2,320,320) -> (1,320,320) complex
        return torch.view_as_complex(x_real_imag.permute(0, 2, 3, 1).contiguous())

    def to_real_imag(x_complex):
        # x: (1,320,320) complex -> (1,2,320,320) real
        return torch.view_as_real(x_complex).permute(0, 3, 1, 2).contiguous()

    # ── Sigma schedule (logarithmic) ──────────────────────────────────
    sigma_start = 20.0
    sigma_end = max(net.sigma_min, 0.02)
    num_levels = 15
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ── Main HQS loop ─────────────────────────────────────────────────
    # Initialise auxiliary variable z with the adjoint estimate
    z_complex = mvue_complex.clone()
    x_complex = mvue_complex.clone()

    # Pre‑compute complex observation? Not needed for data step.

    for sigma in sigma_vals:
        sigma_t = torch.as_tensor(sigma, device=device)
        # Penalty parameter: rho = 1 / sigma^2   (Tweedie relation)
        rho = 1.0 / (sigma * sigma)

        inner_iters = 5
        for _ in range(inner_iters):
            # ── Data subproblem: solve (A^H A + rho I) x = A^H y + rho * z ──
            rhs = mvue_complex + rho * z_complex
            rhs_fft = forward_op.fft(rhs)
            # Denominator = lambda + rho
            x_fft = rhs_fft / (lambda_fft + rho)
            x_complex = forward_op.ifft(x_fft)

            # ── Denoising (prior) subproblem ──
            x_real_imag = to_real_imag(x_complex)
            z_real_imag = net(x_real_imag, sigma_t)
            z_complex = to_complex(z_real_imag)

    # Final image (after HQS loops) – complex
    x_final_complex = x_complex.clone()

    # ── Final data‑consistency refinement (gradient descent) ──────────
    x_final = to_real_imag(x_final_complex)
    # Apply a few steps of gradient descent on the data term
    for _ in range(20):
        grad = forward_op.gradient(x_final, observation)
        x_final = x_final - step_final * grad

    return {'recon': x_final}