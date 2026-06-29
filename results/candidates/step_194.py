import torch
import torch.nn as nn

def solve(**kwargs):
    """
    Two‑stage reconstruction:
    1. Half‑quadratic splitting (HQS) with a pretrained diffusion denoiser,
       solving the data‑consistency subproblem via conjugate gradient (CG).
    2. Deep image prior (DIP) refinement, where a small U‑Net learns a residual
       correction, regularized by the same diffusion prior.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Stage 1: HQS with correct CG
    # ------------------------------------------------------------------
    lam = 0.1                                 # regularization weight
    sigma_list = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02]
    inner_iters = 5
    cg_iters = 15

    x = mvue.clone().to(device)               # initialisation

    # Helper: operator (A^H A + beta I)
    def op_AHA_plus_beta(u, beta):
        grad = forward_op.gradient(u, obs)    # 2 A^H (A u - y)
        AHA_u = grad / 2.0 + mvue             # A^H A u
        return AHA_u + beta * u

    # Conjugate gradient solver
    def cg_solve(b, x0, beta, max_iters=cg_iters, tol=1e-5):
        x = x0.clone()
        r = b - op_AHA_plus_beta(x, beta)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = op_AHA_plus_beta(p, beta)
            alpha = r_dot / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            new_r_dot = torch.dot(r.flatten(), r.flatten())
            if new_r_dot < tol:
                break
            beta_cg = new_r_dot / r_dot
            p = r + beta_cg * p
            r_dot = new_r_dot
        return x

    sigma_tensor = torch.as_tensor(1.0, device=device)
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        beta = lam / (sigma * sigma)           # lambda / sigma^2
        for _ in range(inner_iters):
            # Denoising step (diffusion prior)
            with torch.no_grad():
                z = net(x, sigma_tensor)
            z = z * support                    # enforce support

            # Data‑consistency step: solve (A^H A + beta I)x = beta z + mvue
            rhs = mvue + beta * z
            x = cg_solve(rhs, x0=z, beta=beta)

    x_hqs = x * support

    # ------------------------------------------------------------------
    # Stage 2: DIP refinement with diffusion prior regularisation
    # ------------------------------------------------------------------
    # Small U‑Net for residual learning
    class UNetDIP(nn.Module):
        def __init__(self, in_channels=2, out_channels=2, base_channels=16):
            super().__init__()
            # Encoder
            self.enc1 = self._block(in_channels, base_channels)
            self.enc2 = self._block(base_channels, base_channels*2)
            self.enc3 = self._block(base_channels*2, base_channels*4)
            self.enc4 = self._block(base_channels*4, base_channels*8)
            self.pool = nn.AvgPool2d(2)
            # Bottleneck
            self.bottleneck = self._block(base_channels*8, base_channels*16)
            # Decoder
            self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.dec4 = self._block(base_channels*16 + base_channels*8, base_channels*8)
            self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.dec3 = self._block(base_channels*8 + base_channels*4, base_channels*4)
            self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.dec2 = self._block(base_channels*4 + base_channels*2, base_channels*2)
            self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.dec1 = self._block(base_channels*2 + base_channels, base_channels)
            self.out = nn.Conv2d(base_channels, out_channels, kernel_size=1)

        def _block(self, in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            )

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            b = self.bottleneck(self.pool(e4))
            d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.out(d1)

    net_dip = UNetDIP().to(device)
    for m in net_dip.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # Fixed random latent input (batch=1)
    z_dip = torch.randn(1, 2, 320, 320, device=device)
    optimizer = torch.optim.Adam(net_dip.parameters(), lr=5e-4)

    # Regularisation hyper‑parameters
    sigma_prior = torch.tensor(0.03, device=device)
    lambda_dip = 0.2

    # DIP iterations
    for _ in range(300):
        residual = net_dip(z_dip)
        out = x_hqs + residual                      # residual learning
        out = out * support

        # Data consistency loss
        data_loss = forward_op.loss(out, obs).mean()

        # Diffusion prior loss: keep the output close to its denoised version
        with torch.no_grad():
            denoised = net(out, sigma_prior)
        prior_loss = torch.mean((out - denoised) ** 2)

        total_loss = data_loss + lambda_dip * prior_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    # Final reconstruction
    with torch.no_grad():
        final_residual = net_dip(z_dip)
        recon = x_hqs + final_residual
        recon = recon * support

    return {'recon': recon}