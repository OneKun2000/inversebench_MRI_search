import torch
import math

def solve(**kwargs):
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and freeze network ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Compute sensitivity squared map ----
    maps = forward_op.maps                          # complex (1, C, 320, 320)
    with torch.no_grad():
        sens_sq = (maps.abs() ** 2).sum(dim=1)      # (1, 320, 320) real
        sens_sq_max = sens_sq.amax().item()
    L = 2.0 * sens_sq_max                           # Lipschitz constant of gradient

    # ---- Schedule of sigma (logarithmic, decreasing) ----
    sigma_max = min(net.sigma_max, 80.0)            # start high, cap at 80
    sigma_min = net.sigma_min
    num_levels = 20
    sigmas = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        num_levels,
        device=device
    ).tolist()

    # ---- Initialisation ----
    x = mvue.clone()                                # current image estimate
    z = net(mvue, torch.as_tensor(sigma_max, device=device))   # first denoised
    u = torch.zeros_like(x)                         # dual variable

    # ---- Helper: pixelwise data + quadratic update ----
    # sens_sq is (1,1,320,320) for broadcasting with (1,2,320,320)
    sens_sq_bc = sens_sq.unsqueeze(1)               # (1,1,320,320)

    # ---- Main ADMM loop over noise levels ----
    inner_iters = 5
    # rho schedule: strong at high sigma, weak at low sigma
    rho_high = 0.2 * L
    rho_low  = 0.001 * L

    with torch.no_grad():
        for sigma in sigmas:
            # current penalty parameter
            rho = rho_high * (sigma / sigma_max) + rho_low
            sigma_t = torch.as_tensor(sigma, device=device)
            for _ in range(inner_iters):
                # 1) x-update (closed-form solution of data + quadratic penalty)
                numerator = mvue + rho * (z - u)          # shape (1,2,320,320)
                # denominator: rho + sens_sq  (real, broadcastable)
                denom = rho + sens_sq_bc                  # (1,1,320,320)
                x = numerator / denom

                # 2) z-update (denoising)
                x_plus_u = x + u
                z = net(x_plus_u, sigma_t)

                # 3) dual update
                u = u + (x - z)

        # ---- Final data‑consistency refinement (no denoiser) ----
        step = 0.5 / L
        for _ in range(10):
            grad = forward_op.gradient(x, observation)
            x = x - step * grad

    return {'recon': x}