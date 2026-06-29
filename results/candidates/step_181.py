import torch
import torch.nn as nn

# -------------------------------------------------------------------
# Helper: small UNet for deep image prior
# -------------------------------------------------------------------
class UNetDIP(nn.Module):
    def __init__(self, in_channels=2, out_channels=2, base_channels=32):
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
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

# -------------------------------------------------------------------
def solve(**kwargs):
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil support mask
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)  # (1,1,320,320)

    # ------------------------------------------------------------------
    # Phase 1: HQS with corrected CG
    # ------------------------------------------------------------------
    lam = 0.2                                  # regularization weight
    sigma_list = [0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02]
    inner_iters = 3                            # alternating steps per sigma
    cg_iters = 12                              # CG iterations

    x = mvue.clone().to(device)                # initialisation

    # Helper: A^H A + beta I operator (gradient includes factor 2)
    # A^H A u = grad(u,obs)/2 + mvue
    def AHA_plus_beta(u, beta):
        grad_u = forward_op.gradient(u, obs)   # 2*A^H(A u - y)
        AHA_u = grad_u / 2.0 + mvue            # A^H A u
        return AHA_u + beta * u

    # Conjugate gradient solver
    def cg_solve(b, x0, beta, max_iters=cg_iters, tol=1e-5):
        x = x0.clone()
        r = b - AHA_plus_beta(x, beta)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = AHA_plus_beta(p, beta)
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
        beta = lam / (sigma * sigma)
        for _ in range(inner_iters):
            # Denoising step (diffusion prior)
            with torch.no_grad():
                z = net(x, sigma_tensor)
            z = z * support
            # Data-consistency step (CG)
            rhs = mvue + beta * z
            x = cg_solve(rhs, x0=z, beta=beta)

    # Final refinement with smallest sigma
    sigma_final = torch.as_tensor(0.02, device=device)
    beta_final = lam / (sigma_final * sigma_final)
    with torch.no_grad():
        z = net(x, sigma_final)
    z = z * support
    rhs = mvue + beta_final * z
    x = cg_solve(rhs, x0=z, beta=beta_final, max_iters=15)
    x_hqs = x * support

    # ------------------------------------------------------------------
    # Phase 2: DIP refinement with diffusion regulariser
    # ------------------------------------------------------------------
    # Build small UNet
    net_dip = UNetDIP(in_channels=2, out_channels=2, base_channels=32).to(device)
    # Xavier initialisation
    for m in net_dip.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # Fixed random input
    z_dip = torch.randn(1, 2, 320, 320, device=device)

    # Optimizer
    optimizer = torch.optim.Adam(net_dip.parameters(), lr=0.01)

    # Fixed denoising sigma for regulariser
    sigma_prior = torch.tensor(0.05, device=device)
    lambda_dip = 0.1   # weight for diffusion prior

    # DIP iterations (200 is safe within time budget)
    for _ in range(200):
        out = net_dip(z_dip)
        # Data term
        data_loss = forward_op.loss(out, obs).mean()  # scalar
        # Diffusion prior: output should be close to its denoised version
        with torch.no_grad():
            denoised = net(out, sigma_prior)
        prior_loss = torch.mean((out - denoised) ** 2)
        total_loss = data_loss + lambda_dip * prior_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    # Final output
    recon = net_dip(z_dip) * support

    return {'recon': recon}