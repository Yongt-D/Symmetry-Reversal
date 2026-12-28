"""what a textbook would do with the same scores of the same judge, for comparison with the exact test: three ways to say which kinds of error are present

places   the best place of every unit by itself, a robust linear fit over all of them (Tukey), t and F tests with standard errors that allow for blocks
wald     all six sizes at the best total score, standard errors from the slopes of the blocks (sandwich), chi-square tests
largest  all six sizes at the best total score, everything larger than eps is reported, no test
All of them test five kinds at once (Holm at level alpha) and report sizes from eps on, as the audit does."""
import numpy as np
import torch
from scipy import stats

from reversal_audit import COLS


def holm(p, alpha):
    out, m = [], len(p)
    for i, k in enumerate(sorted(p, key=p.get)):
        if p[k] > alpha / (m - i):
            break
        out.append(k)
    return out


def decide(theta, cov, df, kinds, alpha, eps):
    p = {}
    for k in kinds:
        c = COLS[k]
        w = float(theta[c] @ np.linalg.pinv(cov[np.ix_(c, c)]) @ theta[c]) / len(c)
        p[k] = float(stats.f.sf(w, len(c), df)) if df else float(stats.chi2.sf(w * len(c), len(c)))
    return dict(error=theta.tolist(), found=[k for k in holm(p, alpha) if np.linalg.norm(theta[COLS[k]]) >= eps], p=p)


def places(t, alpha=.05, eps=.5):
    n, r = t.c.shape[-1], t.r
    k = t.c.flatten(1).argmax(1)
    d = -torch.stack([k % n - r, k // n - r], 1).double().cpu().numpy()                 # error as this unit sees it
    x, b = t.phi.double().cpu().numpy(), t.block.cpu().numpy()                          # (units, 2, 6)
    a, y = x.reshape(-1, 6), d.reshape(-1)
    w = np.ones(len(d))
    for _ in range(50):
        v = np.repeat(w, 2)
        th = np.linalg.lstsq(a * v[:, None] ** .5, y * v ** .5, rcond=None)[0]
        e = np.hypot(*(d - x @ th).T)
        s = max(np.median(e) / 1.177, .3)                                               # 1.177: median length of a 2-D normal vector
        new = np.clip(1 - (e / (4.685 * s)) ** 2, 0, None) ** 2
        if np.abs(new - w).max() < 1e-4:
            break
        w = new
    u = (d - x @ th) * w[:, None]
    slope = np.where((e < 4.685 * s), (1 - (e / (4.685 * s)) ** 2) * (1 - 3 * (e / (4.685 * s)) ** 2), 0)      # mean derivative of the influence function, isotropic part
    slope = .5 * (slope + w)
    h = np.linalg.pinv(np.einsum("n,nab,nac->bc", slope, x, x))
    g = np.zeros((t.blocks, 6))
    np.add.at(g, b, np.einsum("nab,na->nb", x, u))
    m = t.blocks
    return decide(th, h @ (g.T @ g) @ h * m / max(m - 6, 1), max(m - 6, 1), t.kinds, alpha, eps)


def wald(t, alpha=.05, eps=.5, h=1.):
    th = t.best(t.kinds, torch.zeros(6, device=t.c.device))
    e = torch.eye(6, device=th.device) * h
    a = t.per_block(torch.cat([th + e, th - e]))
    g = ((a[:, :6] - a[:, 6:]) / (2 * h)).double().cpu().numpy()
    p = torch.cat([th + x * e[i] + y * e[j] for i in range(6) for j in range(6) for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1))]).view(-1, 6)
    v = t.total(p).double().cpu().numpy().reshape(6, 6, 4)
    H = -(v[..., 0] - v[..., 1] - v[..., 2] + v[..., 3]) / (4 * h * h)
    H = (H + H.T) / 2
    l, q = np.linalg.eigh(H)
    H = q @ np.diag(np.maximum(l, 1e-6 * max(l.max(), 1e-6))) @ q.T                     # flat or bent the wrong way: no information
    m = t.blocks
    g = g - g.mean(0)
    i = np.linalg.inv(H)
    x = th.double().cpu().numpy()
    return decide(x, i @ (g.T @ g) @ i * m / (m - 1), 0, t.kinds, alpha, eps), dict(error=x.tolist(), found=[k for k in t.kinds if np.linalg.norm(x[COLS[k]]) >= eps])


def textbook(t, alpha=.05, eps=.5):
    a, b = wald(t, alpha, eps)
    return dict(places=places(t, alpha, eps), wald=a, largest=b)
