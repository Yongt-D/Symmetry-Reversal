"""Exchange test: turns, changes of scale, and shears of a whole slide or city, tested without any symmetry of the scenes.

If theta is the true error, any scene could as well lie at another place of the acquisition.  The test takes theta back, lets whole
blocks exchange their places at random, and asks whether the scores still know where the blocks came from.  A shift is the same at
all places and is not tested; it is fitted anew for every theta, and whatever is one-sided in all scenes (sun, leaning roofs) goes
with it.  The p-value is exact for every number of blocks if the scenes of different places are exchangeable.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .reading import columns, neighbours
from .search import accepted, critical, region

TREND = ("turn", "scale", "shear1", "shear2")


class Exchange:
    """scores of all moves of the units of one acquisition: maps (n,d,d), places s (n,2) with 1 at the edge, block of every unit"""

    def __init__(self, maps, s, block, times=499, seed=0):
        use = (maps - maps.mean((1, 2), keepdim=True)).abs().amax((1, 2)) > 1e-3
        maps, s = maps[use], s[use].to(maps)
        self.c, self.r = maps.flatten(1), maps.shape[-1] // 2
        _, b = np.unique(np.asarray(block)[use.cpu().numpy()], return_inverse=True)
        self.block, self.blocks = torch.from_numpy(b).to(maps.device), int(b.max()) + 1
        home = torch.zeros(self.blocks, 2).to(maps).index_add_(0, self.block, s) / torch.bincount(self.block)[:, None]
        self.middle = home.mean(0)                                                        # does not change when blocks exchange their places
        s, home = s - self.middle, home - self.middle
        g = torch.Generator().manual_seed(seed)
        new = torch.stack([torch.randperm(self.blocks, generator=g) for _ in range(times)]).to(maps.device)
        away = (s - home[self.block])[:, None] + home[new][:, self.block].transpose(0, 1)  # a unit keeps its place within the block
        self.phi = columns(torch.cat([s[:, None], away], 1).flatten(0, 1))[:, :, 2:].view(len(s), 1 + times, 2, 4)      # first the data, then the exchanges
        self.gram = torch.linalg.inv(torch.einsum("nmap,nmaq->mpq", self.phi, self.phi))
        self.home = columns(home)[:, :, 2:].double()
        self.step = torch.tensor([d for d in (1.5, 3., 5., 8., 12.) if d <= self.r / 2.4]).to(maps)
        # best move of every unit within 16 pixels of every whole pixel
        size = 2 * self.r + 1
        k = torch.cat([F.max_pool2d(m, 33, 1, return_indices=True)[1][:, 0] for m in F.pad(maps[:, None], (16,) * 4, value=-1e30).split(64)])
        self.top = torch.stack([k % (size + 32) - 16, torch.div(k, size + 32, rounding_mode="floor") - 16], -1).flatten(1, 2).float() - self.r

    def read(self, v):
        """v (n,m,2) moves -> (n,m) scores"""
        k, w = neighbours(v, self.r)
        return sum(w[..., q] * self.c.gather(1, k[..., q]) for q in range(16))

    def undo(self, theta, shift):
        """move that takes the error back at every unit: theta (m,4), shift (2,) -> (n,m,2)"""
        return -shift - torch.einsum("nap,mp->nma", self.phi[:, 0], theta)

    def shift(self, theta, start):
        """common shift with the best total score; it does not depend on the places except through the hypothesis"""
        base, v, h = self.undo(theta[None], 0 * start), start, 2.
        f = lambda c: self.read(base - c).sum(0)
        best = float(f(v[None])[0])
        while h > .1:
            c = v + h * torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]).to(v)
            q = f(c)
            i = int(q.argmax())
            if float(q[i]) > best + 1e-6 * (1 + abs(best)):
                best, v = float(q[i]), c[i]
            else:
                h /= 2
        return v

    # -------------------------------------------------------------------------------------------------------------- statistics
    def tilted(self, base, h=3.):
        """base (n,m,2) -> (m,4,4): column k is the step that asks for kind k alone, the others adapt.  It uses the mean curvature of
        all scores and the set of all places, which no exchange changes"""
        m, e = base.shape[1], torch.tensor([[h, 0.], [0., h], [h, h]]).to(base)
        t = self.read(torch.cat([base, (base[:, :, None] + e).flatten(1, 2), (base[:, :, None] - e).flatten(1, 2)], 1)).sum(0)
        q = (2 * t[:m, None] - t[m:4 * m].view(m, 3) - t[4 * m:].view(m, 3)).double() / h ** 2
        both = (q[:, 2] - q[:, 0] - q[:, 1]) / 2
        w, u = torch.linalg.eigh(torch.stack([q[:, 0], both, both, q[:, 1]], 1).view(m, 2, 2))
        c = (u * torch.maximum(w, .1 * w.abs().amax(1, keepdim=True).clamp(min=1e-6))[:, None]) @ u.transpose(1, 2)
        c = torch.einsum("bap,mac,bcq->mpq", self.home, c, self.home)
        d = c.diagonal(dim1=1, dim2=2).sqrt()
        w, u = torch.linalg.eigh(c / d[:, :, None] / d[:, None, :])
        c = torch.linalg.inv((u * w.clamp(min=.05)[:, None]) @ u.transpose(1, 2)) / d[:, :, None] / d[:, None, :]
        return (c / c.diagonal(dim1=1, dim2=2)[:, None]).float()

    def slope(self, base, move):
        """hypotheses base (n,m,2) and moves of the units for a step of one pixel at the edge, move (n,m,2); one of the two may have
        m = 1: largest normed difference of the scores on both sides, over the steps"""
        out = []
        for i in range(0, max(base.shape[1], move.shape[1]), 100):
            a, w = (x if x.shape[1] == 1 else x[:, i:i + 100] for x in (base, move))
            w = w[:, :, None] * self.step[:, None]
            d = self.read((a[:, :, None] + w).flatten(1, 2)) - self.read((a[:, :, None] - w).flatten(1, 2))
            d = torch.zeros(self.blocks, d.shape[1]).to(d).index_add_(0, self.block, d)
            out.append((d.sum(0).abs() / (d ** 2).sum(0).sqrt().clamp(min=1e-6)).view(-1, len(self.step)).amax(1))
        return torch.cat(out)

    def regression(self, base, phi, gram, limit=6.):
        """every unit looks for its best place within 16 pixels of the hypothesis; moves are cut at 6 pixels and their mean is taken off.
        Do they depend on the place in the acquisition?  Notices hypotheses that are far off in several sizes at once"""
        size = 2 * self.r + 1
        k = (base + self.r).round().clamp(0, size - 1).long()
        y = self.top.gather(1, (k[..., 1] * size + k[..., 0])[..., None].expand(-1, -1, 2)) - base
        y = y * (limit / y.norm(dim=2, keepdim=True).clamp(min=limit))
        y = y - y.mean(0)
        g = torch.einsum("nmap,nma->mp", phi, y.expand(-1, phi.shape[1], -1) if y.shape[1] == 1 else y)
        return (torch.einsum("mp,mpq,mq->m", g, gram, g) / (y ** 2).mean((0, 2)).clamp(min=1e-3)).clamp(min=0).sqrt()

    def draws(self, theta, start):
        """the five statistics of the data (first) and of all random exchanges for the hypothesis theta (4,)"""
        base = self.undo(theta[None], self.shift(theta, start))
        tilt = self.tilted(base)[0]
        return torch.stack([self.slope(base, self.phi @ tilt[:, k]) for k in range(4)] + [self.regression(base, self.phi, self.gram)])

    def look(self, theta, start):
        """exact p-values of the hypothesis theta (4,): for all kinds together, and for every kind before the correction for testing several"""
        own = []
        for t in self.draws(theta, start):
            u = t.sort(descending=True).values
            own.append(torch.searchsorted(-u, -(t - 1e-5), right=True).double() / len(t))
        own = torch.stack(own)
        least = own.amin(0)
        return float((least <= least[0] + 1e-9).double().mean()), {k: float(own[i, 0]) for i, k in enumerate(TREND)}

    def test(self, theta, start):
        return self.look(theta, start)[0]

    def common(self, theta):
        """theta (6,), with places counted from the middle of the acquisition -> its shift with places counted from the middle of the blocks"""
        return theta[:2] + columns(self.middle[None])[0, :, 2:] @ theta[2:6]

    # -------------------------------------------------------------------------------------------------------------- certificate
    def fit(self, theta, shift, free=(0, 1, 2, 3)):
        """best total score, the sizes in `free` and the shift"""
        x, h = torch.cat([shift, theta]), 2.
        e = torch.eye(6).to(x)[[0, 1] + [2 + k for k in free]]
        f = lambda c: torch.cat([self.read(self.undo(q[None, 2:], q[:2])).sum(0) for q in c])
        best = float(f(x[None])[0])
        while h > .1:
            c = x + h * torch.cat([e, -e])
            v = f(c)
            i = int(v.argmax())
            if float(v[i]) > best + 1e-6 * (1 + abs(best)):
                best, x = float(v[i]), c[i]
            else:
                h /= 2
        return x[2:], x[:2]

    def certificate(self, theta, alpha=.05, largest=16.):
        """theta (6,): what the audit has found.  p-value of "no error of these kinds", best sizes, and regions that hold together
        with probability 1 - alpha; a kind is certified if no hypothesis is accepted in which its size is zero"""
        size, shift = self.fit(theta[2:], self.common(theta))
        out = dict(p_none=self.test(torch.zeros_like(size), shift), sizes=dict(zip(TREND, size.tolist())), regions=None, certified=[])
        limit = critical(self.draws(size, shift)[:, 1:], alpha)[0]
        one = self.phi[:, :1]

        def largest_statistic(t):
            v = []
            for q in t.split(max(1, 16000 // len(self.c))):
                base = self.undo(q, shift)
                tilt = self.tilted(base)
                s = [self.slope(base, torch.einsum("nap,mp->nma", one[:, 0], tilt[:, :, k])) / limit[k] for k in range(4)]
                v.append(torch.stack(s + [self.regression(base, one.expand(-1, len(q), -1, -1), self.gram[:1].expand(len(q), -1, -1)) / limit[4]]).amax(0))
            return torch.cat(v)
        test = lambda t: self.test(t, shift) > alpha
        at = accepted(largest_statistic, test, [size], [0, 1, 2, 3], runs=6)
        if at is None:
            return out
        out["regions"] = {}
        for k, name in enumerate(TREND):
            rest = [q for q in range(4) if q != k]

            def accept(x, last, runs=2):
                a, b = (at if last is None else last).clone(), at.clone()
                a[k] = b[k] = x
                part = float(x / at[k]) if abs(float(at[k])) > 1e-6 else -1.
                together = [part * at] if 0 <= part <= 1 else []                          # all sizes shrink, down to "no error of these kinds"
                return accepted(largest_statistic, test, [a, self.fit(b, shift, rest)[0]] + together, rest, runs)
            up, down = region(accept, at[k], [1., -1.], largest, .4, .15)
            end = [float(at[k]) - down, float(at[k]) + up]
            if accept(torch.zeros(()).to(at), None, 6) is None:
                out["certified"].append(name)
            else:
                end = [min(end[0], 0.), max(end[1], 0.)]
            out["regions"][name] = end
        return out
