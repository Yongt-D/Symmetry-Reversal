"""Is there any hypothesis with a given size of one kind that an exact test does not reject?  The region of a kind is a projection, so one
accepted choice of the other sizes is enough, and a search that stops too early would make the region too small.  The largest statistic is not
smooth and has several valleys; an evolution strategy with an adapting covariance matrix (Hansen and Ostermeier 2001) finds its way through
them, a search along the axes does not."""
import numpy as np
import torch


def evolve(f, test, x0, free, seed=0, generations=30, size=32, far=6.):
    """f (m,d) -> (m,): the largest statistic in units of its critical value; test(x): exact test, true if x is accepted; free: the
    coordinates that may move.  Returns (accepted hypothesis or None, best hypothesis, its value)"""
    n, half, g = len(free), size // 2, np.random.default_rng(seed)
    w = np.log(half + .5) - np.log(np.arange(1, half + 1))
    w /= w.sum()
    me = 1 / (w ** 2).sum()
    cc, cs = (4 + me / n) / (n + 4 + 2 * me / n), (me + 2) / (n + me + 5)
    c1 = 2 / ((n + 1.3) ** 2 + me)
    cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
    damp, norm = 1 + 2 * max(0, np.sqrt((me - 1) / (n + 1)) - 1) + cs, np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    mean, cov, pc, ps, step = np.zeros(n), np.eye(n), np.zeros(n), np.zeros(n), 1.
    best, x, tried, past = float(f(x0[None])[0]), x0, 0, []
    if best < 1.05 and test(x0):
        return x0, x0, best
    for t in range(generations):
        d, b = np.linalg.eigh((cov + cov.T) / 2)
        d = np.sqrt(np.maximum(d, 1e-12))
        y = (g.standard_normal((size, n)) * d) @ b.T
        c = x0[None].repeat(size, 1)
        c[:, free] += torch.from_numpy(np.clip(mean + step * y, -far, far)).to(x0)
        v = f(c).cpu().numpy()
        order = np.argsort(v)
        if v[order[0]] < best:
            best, x = float(v[order[0]]), c[order[0]]
            if best < 1.05 and tried < 12:
                tried += 1
                if test(x):
                    return x, x, best
        y = y[order[:half]]
        move = w @ y
        mean = mean + step * move
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (b @ ((b.T @ move) / d))
        calm = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * t + 2)) < (1.4 + 2 / (n + 1)) * norm
        pc = (1 - cc) * pc + calm * np.sqrt(cc * (2 - cc) * me) * move
        cov = (1 - c1 - cm) * cov + c1 * (np.outer(pc, pc) + (1 - calm) * cc * (2 - cc) * cov) + cm * (y.T * w) @ y
        step = min(step * np.exp(cs / damp * (np.linalg.norm(ps) / norm - 1)), 3.)
        past.append(best)
        if step * d.max() < .02 or (t >= 10 and best > 1.05 and past[-9] - best < .005):        # no progress for eight generations
            break
    return (x if best < 1.3 and test(x) else None), x, best


def accepted(f, test, starts, free, runs=2, seed=0):
    """several runs, first from the given starts, then from random places around the best one, until one hypothesis is accepted"""
    low, place = np.inf, starts[0]
    for r in range(max(runs, len(starts))):
        if r < len(starts):
            x = starts[r]
        else:
            x = place.clone()
            x[free] += torch.from_numpy(1.5 * np.random.default_rng(1000 + seed + r).standard_normal(len(free))).to(x)
        a, y, v = evolve(f, test, x, free, seed + 17 * r)
        if a is not None:
            return a
        if v < low:
            low, place = v, y
    return None


def critical(null, alpha):
    """null (kinds, draws): values that the statistics may have at most without the smallest p-value being rejected; and that p-value"""
    top = [t.sort(descending=True).values for t in null]
    rank = torch.stack([torch.searchsorted(-u, -(t - 1e-5), right=True) for u, t in zip(top, null)]).amin(0)
    r = max(int(rank.sort().values[int(alpha * len(rank))]), 1)
    return [float(u[r - 1]) for u in top], r / len(rank)


def region(accept, at, ways, largest, first=.25, fine=.1):
    """how far a size can move from `at` in every way before no choice of the others is accepted; accept(x, last) -> hypothesis or None"""
    ends = []
    for way in ways:
        last, lo, hi = None, 0., first
        while hi < largest:
            c = accept(at + hi * way, last)
            if c is None:
                break
            last, lo, hi = c, hi, 1.6 * hi
        while hi - lo > fine and hi < largest:
            m = (lo + hi) / 2
            c = accept(at + m * way, last)
            if c is None:
                hi = m
            else:
                last, lo = c, m
        ends.append(hi)
    return ends
