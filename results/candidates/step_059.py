import torch
import torch.nn as nn
import torch.optim as optim
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract arguments
    # ------------------------------------------------------------------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps                      # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)  # (1,1,320,320)

    # ------------------------------------------------------------------
    # Helper: conjugate gradient solver for (A^H A + β I) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, x0, beta, max_iters=10, tol=1e-6):
        x = x0.clone()
        # residual = b - (A^H A x + β x)
        # A^H A x = grad(x, obs) + mvue
        r = b - (forward_op.gradient(x, obs) + mvue + beta * x)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + mvue + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap
            r_dot_new = torch.dot(r_new.flatten(), r_new.flatten())
            if r_dot_new < tol:
                r = r_new
                break
            beta_cg = r_dot_new / r_dot
            p = r_new + beta_cg * p
            r = r_new
            r_dot = r_dot_new
        return x

    # ------------------------------------------------------------------
    # Step 1: HQS reconstruction with diffusion denoiser
    # ------------------------------------------------------------------
    lam = 0.1                                   # regularization weight
    n_sigma = 20                                # number of noise levels
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)                                   # decreasing order

    x = mvue.clone()                           # initial estimate

    for sigma in sigma_list:
        beta = lam / (sigma * sigma)           # β = λ / σ²

        # Denoising step (prior)
        with torch.no_grad():
            z = net(x, sigma)
        z = z * support                        # enforce support

        # Data‑consistency step (CG with warm start)
        rhs = mvue + beta * z
        x = cg_solve(rhs, x0=x, beta=beta)     # warm start from previous x

    # Final refinement at sigma_min
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_final * sigma_final)
    with torch.no_grad():
        z = net(x, sigma_final)
    z = z * support
    rhs = mvue + beta_final * z
    x = cg_solve(rhs, x0=x, beta=beta_final, max_iters=15)

    # ------------------------------------------------------------------
    # Step 2: Deep Image Prior refinement
    # ------------------------------------------------------------------
    class DIPNet(nn.Module):
        """Small U‑Net for single‑image fitting."""
        def __init__(self, in_ch=2, out_ch=2, base_filters=32, depth=4):
            super().__init__()
            self.encoder = nn.ModuleList()
            self.decoder = nn.ModuleList()
            ch = in_ch
            for i in range(depth):
                self.encoder.append(nn.Conv2d(ch, base_filters * (2**i), 3, padding=1))
                self.encoder.append(nn.GroupNorm(4, base_filters * (2**i)))
                self.encoder.append(nn.ReLU(inplace=True))
                self.encoder.append(nn.Conv2d(base_filters * (2**i), base_filters * (2**(i+1)), 3, stride=2, padding=1))
                self.encoder.append(nn.GroupNorm(4, base_filters * (2**(i+1))))
                self.encoder.append(nn.ReLU(inplace=True))
                ch = base_filters * (2**(i+1))

            self.mid = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1),
                nn.GroupNorm(4, ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch, ch, 3, padding=1),
                nn.GroupNorm(4, ch),
                nn.ReLU(inplace=True),
            )

            for i in range(depth, 0, -1):
                self.decoder.append(nn.ConvTranspose2d(base_filters * (2**i), base_filters * (2**(i-1)), 2, stride=2))
                self.decoder.append(nn.GroupNorm(4, base_filters * (2**(i-1))))
                self.decoder.append(nn.ReLU(inplace=True))
                self.decoder.append(nn.Conv2d(base_filters * (2**i), base_filters * (2**(i-1)), 3, padding=1))
                self.decoder.append(nn.GroupNorm(4, base_filters * (2**(i-1))))
                self.decoder.append(nn.ReLU(inplace=True))

            self.out = nn.Conv2d(base_filters, out_ch, 1)

        def forward(self, x):
            skips = []
            for layer in self.encoder:
                x = layer(x)
                if isinstance(layer, nn.Conv2d) and layer.stride == (1,1):
                    skips.append(x)
            x = self.mid(x)
            for layer in self.decoder:
                if isinstance(layer, nn.ConvTranspose2d):
                    x = layer(x)
                    skip = skips.pop()
                    x = torch.cat([x, skip], dim=1)
                else:
                    x = layer(x)
            return self.out(x)

    # DIP settings
    dip_max_iter = 200
    dip_lr = 0.01
    tv_weight = 1e-5

    # Fixed random input
    torch.manual_seed(42)
    z0 = torch.rand(1, 2, 320, 320, device=device) * 2 - 1  # uniform [-1,1]

    dip_net = DIPNet().to(device)
    optimizer = optim.Adam(dip_net.parameters(), lr=dip_lr)
    best_img = x.clone()
    best_loss = float('inf')
    mse_loss = nn.MSELoss()

    for it in range(dip_max_iter):
        dip_net.train()
        optimizer.zero_grad()
        img = dip_net(z0)                        # reconstructed image
        # Data consistency loss (mean squared error over k‑space)
        dc_loss = forward_op.loss(img, obs).mean()  # sum -> mean for stability
        # Total variation regularisation (isotropic)
        diff_x = img[:, :, 1:, :] - img[:, :, :-1, :]
        diff_y = img[:, :, :, 1:] - img[:, :, :, :-1]
        tv_loss = (diff_x.abs().mean() + diff_y.abs().mean()) * tv_weight
        total_loss = dc_loss + tv_loss
        total_loss.backward()
        optimizer.step()

        with torch.no_grad():
            if dc_loss.item() < best_loss:
                best_loss = dc_loss.item()
                best_img = img.detach().clone()

        # Early exit if loss stabilises (optional)
        if it > 50 and (total_loss.item() < best_loss * 0.999 or total_loss.item() > best_loss * 1.5):
            pass  # not stopping, continue to full iterations

    # Use best image from DIP
    x = best_img * support

    return {'recon': x}