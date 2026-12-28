"""The judge: rates how well a label mask fits an image, and cannot tell a direction or a position.

Nine features of the surroundings of a pixel, three 1x1 convolutions, 1574 weights.  `score_maps` returns the score of
the label for all moves within a window at once (eight cross-correlations by FFT).
"""
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- filters that are symmetric under flips and quarter turns
def box(x, k):
    """mean over k x k pixels"""
    p = k // 2
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode="reflect"), k, 1)


def gauss(x, sigma):
    r = int(3 * sigma + .5)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    w = torch.exp(-t ** 2 / (2 * sigma ** 2))
    w = (w / w.sum()).view(1, 1, 1, -1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), w)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), w.transpose(2, 3))


def sobel(x):
    k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    x = F.pad(x, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(x, k), F.conv2d(x, k.transpose(2, 3))


def disc(r, device, dtype):
    t = torch.arange(-r, r + 1, device=device, dtype=dtype)
    return ((t[:, None] ** 2 + t[None] ** 2) <= r * r).to(dtype).view(1, 1, 2 * r + 1, 2 * r + 1)


def dilate(m, r):
    return (F.conv2d(m, disc(r, m.device, m.dtype), padding=r) > .5).to(m.dtype)


def double_angle(gx, gy):
    """cos and sin of twice the angle of a gradient, and its length; the sign of the gradient drops out"""
    n = gx ** 2 + gy ** 2
    return torch.cat([(gx ** 2 - gy ** 2) / (n + 1e-9), 2 * gx * gy / (n + 1e-9)], 1), n.sqrt()


# ------------------------------------------------------------------------------------------- what the judge sees and predicts
def features(x):
    """x (n,3,h,w), values 0..255 -> nine features, double angle of the image gradient, mask of recorded pixels"""
    known = (x.sum(1, keepdim=True) > 0).to(x.dtype)
    m = known.sum((2, 3), keepdim=True).clamp(min=1)
    mean = (x * known).sum((2, 3), keepdim=True) / m
    std = (((x - mean) ** 2 * known).sum((2, 3), keepdim=True) / m).sqrt() + 1e-3
    c = (x - mean) / std * known
    g = x.mean(1, keepdim=True)
    f = [c, c[:, 0:1] - c[:, 1:2], c[:, 1:2] - c[:, 2:3]]
    f += [torch.log1p((box(g * g, k) - box(g, k) ** 2).clamp(min=0).sqrt()) for k in (3, 9)]
    beta, length = double_angle(*sobel(gauss(g, 1.)))
    q = (length / (box(length, 41) + 1e-3)).clamp(max=4)
    return torch.cat(f + [q, box(q, 5)], 1), beta, known


def describe(y):
    """y (n,1,h,w) mask of 0 and 1 -> indicator maps of the five bands, double angle of the outline, where it is defined"""
    inner = 1 - dilate(1 - y, 3)                                  # farther than 3 pixels inside
    near, far = dilate(y, 4), dilate(y, 12)
    bands = torch.cat([inner, y - inner, near - y, far - near, 1 - far], 1)
    alpha, _ = double_angle(*sobel(gauss(y, 2.)))
    o = bands[:, 1:4].sum(1, keepdim=True)
    return bands, alpha * o, o


def log_i0(k):
    return torch.log(torch.special.i0e(k)) + k


class Judge(torch.nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.norm = torch.nn.BatchNorm2d(9, affine=False)
        c = torch.nn.Conv2d
        self.net = torch.nn.Sequential(c(9, width, 1), torch.nn.ReLU(), c(width, width, 1), torch.nn.ReLU(), c(width, 6, 1))
        self.register_buffer("freq", torch.full((5,), .2))

    def forward(self, x):
        f, beta, known = features(x)
        z = self.net(self.norm(f))
        return z[:, :5].log_softmax(1), F.softplus(z[:, 5:6]), beta, known

    def loss(self, x, y, seen):
        """minus the mean log-likelihood of the labels where they stand; `seen`: pixels whose label is known"""
        logp, kappa, beta, known = self(x)
        bands, alpha, o = describe(y)
        k = known * seen
        with torch.no_grad():
            self.freq.mul_(.98).add_(.02 * (bands * k).sum((0, 2, 3)) / k.sum().clamp(min=1))
        ll = (logp * bands).sum(1, keepdim=True) + kappa * (alpha * beta).sum(1, keepdim=True) - log_i0(kappa) * o
        return -(ll * k).sum() / k.sum().clamp(min=1)

    @torch.no_grad()
    def score_maps(self, x, y, seen, window, pieces=1, rim=12):
        """scores of the label of every piece of every image for all moves v, |v| <= window: (n, pieces^2, 2 window+1, 2 window+1)
        c[y, x] belongs to the move (x - window, y - window); also returns the centres of the pieces, from the image centre"""
        logp, kappa, beta, known = self(x)
        bands, alpha, o = describe(y)
        seen = 1 - dilate(1 - seen, rim)                          # bands near unknown labels are unknown as well
        left = torch.cat([logp - self.freq.clamp(min=1e-6).log().view(1, 5, 1, 1), kappa * beta, -log_i0(kappa)], 1) * known
        right = torch.cat([bands, alpha, o], 1) * seen
        r, h = window, x.shape[-1]
        m = r + rim
        w = (h - 2 * m) // pieces
        assert w > 0, "window too large for these images"
        n = w + 2 * r
        out, centre = [], []
        for i in range(pieces):
            for j in range(pieces):
                a, b = m + i * w, m + j * w
                fa = torch.fft.rfft2(left[:, :, a:a + w, b:b + w], (n, n))
                fb = torch.fft.rfft2(right[:, :, a - r:a + w + r, b - r:b + w + r], (n, n))
                c = torch.fft.irfft2((fa.conj() * fb).sum(1), (n, n))[:, :2 * r + 1, :2 * r + 1]
                out.append(c.flip(1, 2))                          # lag l = window - v
                centre.append((b + w / 2 - h / 2, a + w / 2 - h / 2))
        return torch.stack(out, 1), torch.tensor(centre, device=x.device, dtype=x.dtype)
