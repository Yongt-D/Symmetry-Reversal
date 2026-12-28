"""Reversal audit: find, correct, and certify systematic errors of segmentation labels without a single correct label.

    result = audit(images, masks)                                  # the same error in every image
    result = audit(images, masks, group=g, position=p)             # error as a function of the place in an acquisition

images   (n, h, h, 3) uint8            masks (n, h, h) 0/1, as published
group    which images share an error (one name per image); without it all images belong together
position (n, 2) place of the image centres in the acquisition, in pixels (right, down); without it the error is a function of the
         place in the image, the same in every image
block    images that belong together, such as neighbours (one name per image); without it every image is a block
known    (n, h, h) 0/1, pixels whose published label is known; without it all of them
regions  state regions for all sizes in the first round; takes a minute or two for every group
exchange the same for the exchange test, by default as `regions`; it knows turns, scales, and shears only
both     the exchange test searches for errors as well, together with the reversal test; needs positions
further  function that turns the places of the units of a group into more kinds of error, such as `bends`; it needs positions
tables   device on which the scores are read, by default the same as `device`; "cpu" is often faster if the GPU is shared
watch    function that is called with (round, group, Tables) while the scores of all moves are in memory

An error is described by the displacement of the label from the object, xi(s) = Phi(s) theta: a shift, a turn, a change of scale and
two shears, all in pixels at the edge.  What a half turn of the scenes cannot reveal (outlines too large, names exchanged) is not found.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .exchange import Exchange
from .judge import Judge
from .reading import KINDS, STEPS, Field, neighbours
from .search import accepted, critical, region


class Tables:
    """scores of all moves of all units of one acquisition, and everything that is read from them"""

    def __init__(self, maps, s, block, kinds=KINDS, flips=999, seed=0, field=None):
        use = (maps - maps.mean((1, 2), keepdim=True)).abs().amax((1, 2)) > 1e-3
        field = field or Field()
        self.cols, self.width, self.kinds = field.cols, field.width, tuple(kinds) + tuple(field.further)
        self.c, self.phi = maps[use], field(s[use])
        self.at, self.shared = self.phi, None
        place, which = torch.unique(s[use], dim=0, return_inverse=True)
        if 4 * len(place) <= len(which):                                                  # pieces of images: few places, many units
            self.at = field(place)
            self.shared = [(self.c[which == q].flatten(1), (which == q).nonzero()[:, 0]) for q in range(len(place))]
        self.r = maps.shape[-1] // 2
        _, b = np.unique(np.asarray(block)[use.cpu().numpy()], return_inverse=True)
        self.block, self.blocks = torch.from_numpy(b).to(maps.device), int(b.max()) + 1
        g = torch.Generator().manual_seed(seed)
        self.sign = (torch.randint(0, 2, (flips, self.blocks), generator=g) * 2 - 1).to(maps)
        # steps: for kinds that move the units little, also those that move the outermost unit by the same distance
        top, reach = max(.4 * self.r, 4.), float(s.abs().max().clamp(.2, 1.))
        ang = torch.arange(6) * np.pi / 6
        self.step = {}
        for k in self.kinds:
            if len(self.cols[k]) == 2:
                v = torch.stack([torch.stack([d * ang.cos(), d * ang.sin()], 1) for d in STEPS if d <= top]).flatten(0, 1)
            else:
                v = torch.tensor([d for d in STEPS if d <= top / reach])[:, None]
            t = torch.zeros(len(v), self.width)
            t[:, self.cols[k]] = v.float()
            self.step[k] = t.to(maps)

    def read(self, theta):
        """(m,width) hypotheses -> (units, m): scores after the error theta has been taken back, i.e. after a move by -xi"""
        k, w = neighbours(-torch.einsum("nap,mp->nma", self.at, theta), self.r)
        if self.shared is None:
            c = self.c.flatten(1)
            return sum(w[..., q] * c.gather(1, k[..., q]) for q in range(16))
        out = theta.new_empty(len(self.c), len(theta))
        for q, (c, which) in enumerate(self.shared):                                      # units at the same place are read together
            out[which] = (c[:, k[q].flatten()].view(len(c), len(theta), 16) * w[q]).sum(2)
        return out

    def per_block(self, theta):
        o = [torch.zeros(self.blocks, len(t), device=t.device).index_add_(0, self.block, self.read(t)) for t in theta.split(256)]
        return torch.cat(o, 1)

    def total(self, theta):
        return torch.cat([self.read(t).sum(0) for t in theta.split(256)])

    def normed(self, theta, step):
        """difference of the scores on both sides of theta, per block, divided by its scale: (blocks, m, steps); the steps (q,width)
        are the same for all theta or (m,q,width)"""
        m, q = len(theta), step.shape[-2]
        p = torch.cat([(theta[:, None] + step).flatten(0, 1), (theta[:, None] - step).flatten(0, 1)])
        a = self.per_block(p)
        d = (a[:, :m * q] - a[:, m * q:]).view(self.blocks, m, q)
        return d / (d ** 2).sum(0, keepdim=True).sqrt().clamp(min=1e-6)

    def stat(self, theta, kind):
        return self.normed(theta, self.step[kind]).sum(0).abs().amax(1)

    def test(self, theta, extra=None):
        """exact p-values of the hypothesis theta: one for all kinds together, one for every kind, corrected for testing all of them"""
        own, theta = [], theta[None]
        for step in [self.step[k] for k in self.kinds] + ([extra[None]] if extra is not None else []):
            d = self.normed(theta, step)[:, 0]
            t = torch.cat([d.sum(0).abs().amax()[None], (self.sign @ d).abs().amax(1)])
            s = t.sort(descending=True).values
            own.append(torch.searchsorted(-s, -(t - 1e-5), right=True).double() / len(t))
        own = torch.stack(own)
        least = own.amin(0)
        each = {k: float((least <= own[i, 0] + 1e-9).double().mean()) for i, k in enumerate(self.kinds)}
        raw = {k: float(own[i, 0]) for i, k in enumerate(self.kinds)}
        return float((least <= least[0] + 1e-9).double().mean()), each, raw

    # ------------------------------------------------------------------------------------------------------------- fitting
    @staticmethod
    def descend(f, x, cols, h, stop):
        """coordinate search for the smallest value of f"""
        best = float(f(x[None]))
        while h > stop:
            c = x[None].repeat(2 * len(cols), 1)
            for n, q in enumerate(cols):
                c[2 * n, q] += h
                c[2 * n + 1, q] -= h
            v = f(c)
            i = int(v.argmin())
            if float(v[i]) < best - 1e-5 * (1 + abs(best)):
                best, x = float(v[i]), c[i]
            else:
                h /= 2
        return x, best

    def best(self, kinds, theta):
        """largest total score"""
        cols = [q for k in kinds for q in self.cols[k]]
        if "shift" in kinds and float(theta[:2].abs().sum()) == 0:
            g = torch.arange(-self.r + 2, self.r - 1, 2, device=theta.device).float()
            c = theta[None].repeat(len(g) ** 2, 1)
            c[:, :2] = torch.cartesian_prod(g, g)
            theta = c[int(self.total(c).argmax())]
        return self.descend(lambda t: -self.total(t), theta, cols, 4., .1)[0]

    def peak(self, kinds, theta):
        """best score between the pixels, from a parabola through three points along every size; steadier than the top of the interpolated scores"""
        cols = [q for k in kinds for q in self.cols[k]]
        e = torch.eye(self.width, device=theta.device)[cols]
        v = self.total(torch.cat([theta[None], theta + e, theta - e]))
        p, m = v[1:1 + len(cols)], v[1 + len(cols):]
        b = 2 * v[0] - p - m
        u = theta.clone()
        u[cols] += torch.where(b > 0, (p - m) / (2 * b.clamp(min=1e-9)), torch.zeros_like(b)).clamp(-.5, .5)
        return u

    def worst(self, theta, kinds, extra=None):
        s = [self.stat(theta, k) * (.7 if len(self.cols[k]) == 2 else 1.) for k in kinds]
        return torch.stack(s).amax(0)

    def centre(self, kinds, theta, far=1.5):
        """nearby centre of symmetry: the least rejected sizes"""
        cols = [q for k in kinds for q in self.cols[k]]
        f = lambda t: self.worst(t, kinds) + 1e6 * ((t - theta).abs().amax(1) > far)
        return self.descend(f, theta, cols, 1., .05)[0]

    def look(self, theta, second=None):
        """p-value of the hypothesis theta for all kinds together, and of every kind before the correction for testing several.  If the
        exchange test takes part (`second`), it is twice the smaller of the two"""
        p, _, raw = self.test(theta)
        if second is not None:
            q, more = second.look(theta[2:6], second.common(theta))
            p, raw = min(1., 2 * min(p, q)), {k: min(1., 2 * min(raw[k], more.get(k, 1.))) for k in self.kinds}
        return p, raw

    def find(self, alpha=.05, eps=.5, second=None):
        """kinds of error one after the other, the most rejected one first"""
        theta, found = torch.zeros(self.width, device=self.c.device), []
        p, raw = self.look(theta, second)
        first = p
        while p <= alpha:
            for k in sorted((k for k in self.kinds if k not in found and raw[k] <= alpha), key=lambda k: (raw[k], -float(self.stat(theta[None], k)))):
                f = self.best(found + [k], theta)
                u = self.centre(found + [k], f)
                e = self.test(u)[1]
                if min(e[q] for q in found + [k]) <= alpha:       # the scores have no centre of symmetry here
                    u = self.peak(found + [k], f)
                if float(u[self.cols[k]].norm()) >= eps:
                    break
            else:
                break
            theta, found = u, found + [k]
            p, raw = self.look(theta, second)
        for k in list(found):
            if float(theta[self.cols[k]].norm()) < eps:
                found.remove(k)
                theta[self.cols[k]] = 0
        return theta, found, first, p

    # ------------------------------------------------------------------------------------------------------------- regions
    def curvature(self, theta, h=3.):
        """(m,width) -> (m,width,width) curvature of the total score, from sums of the scores on both sides of theta, which reversals leave as they are"""
        w = self.width
        one = torch.eye(w)
        pair = [(i, j) for i in range(w) for j in range(i + 1, w)]
        n = w + len(pair)
        v = h * torch.stack(list(one) + [one[i] + one[j] for i, j in pair]).to(theta)
        t = self.total(torch.cat([theta[:, None], theta[:, None] + v, theta[:, None] - v], 1).flatten(0, 1)).view(len(theta), -1)
        q = (2 * t[:, :1] - t[:, 1:1 + n] - t[:, 1 + n:]).double() / h ** 2
        c = torch.diag_embed(q[:, :w])
        for m, (i, j) in enumerate(pair):
            c[:, i, j] = c[:, j, i] = (q[:, w + m] - q[:, i] - q[:, j]) / 2
        d = c.diagonal(dim1=1, dim2=2).clamp(min=1e-3 * float(q.abs().max()) + 1e-9).sqrt()
        w, u = torch.linalg.eigh(c / d[:, :, None] / d[:, None, :])
        return (u * w.clamp(min=.1)[:, None]) @ u.transpose(1, 2) * d[:, :, None] * d[:, None, :]          # kept away from singular

    def tilted(self, theta):
        """steps that ask for one kind alone: its size changes, and the others adapt so that the total score falls least; kind -> (m,q,width)"""
        inv, out = torch.linalg.inv(self.curvature(theta)), {}
        for k in self.kinds:
            j = self.cols[k]
            out[k] = torch.einsum("map,qp->mqa", inv[:, :, j] @ torch.linalg.inv(inv[:, j][:, :, j]), self.step[k][:, j].double()).float()
        return out

    def to_best(self, theta, hat):
        """step from theta for which the scores on both sides TOGETHER are largest; reversals leave this sum as it is"""
        f = lambda d: -self.total(theta + d) - self.total(theta - d)
        return self.descend(f, hat - theta, list(range(self.width)), 1., .2)[0]

    def draws(self, theta, hat=None):
        """statistics of the data (first) and of all random reversals, for every kind and for the step to the best place"""
        theta, step = theta[None], self.tilted(theta[None])
        d = [self.normed(theta, step[k])[:, 0] for k in self.kinds]
        if hat is not None:
            far = self.to_best(theta[0], hat)
            if float(far.abs().max()) >= 1:                                               # shorter ones only see errors of the interpolation
                d.append(self.normed(theta, far[None])[:, 0])
        return torch.stack([torch.cat([a.sum(0).abs().amax()[None], (self.sign @ a).abs().amax(1)]) for a in d])

    def p(self, theta, hat):
        """exact p-value of the hypothesis theta (width,) in the test for the regions; hat: place of the best score"""
        own = []
        for t in self.draws(theta, hat):
            s = t.sort(descending=True).values
            own.append(torch.searchsorted(-s, -(t - 1e-5), right=True).double() / len(t))
        least = torch.stack(own).amin(0)
        return float((least <= least[0] + 1e-9).double().mean())

    def regions(self, theta, alpha=.05, largest=24.):
        """for every kind: how far its size can move before the test rejects every choice of the other sizes.  All regions hold
        together with probability 1 - alpha.  None if the test accepts no hypothesis at all"""
        hat = self.best(self.kinds, theta)
        limit, rank = critical(self.draws(theta)[:, 1:], alpha)
        normal = float(torch.distributions.Normal(0., 1.).icdf(torch.tensor(1 - rank / 2)))

        def largest_statistic(t):
            step = self.tilted(t)
            s = [self.normed(t, step[k]).sum(0).abs().amax(1) / c for k, c in zip(self.kinds, limit)]
            a = self.per_block(torch.cat([hat[None].expand(len(t), -1), 2 * t - hat]))
            d = a[:, :len(t)] - a[:, len(t):]
            far = d.sum(0).abs() / (d ** 2).sum(0).sqrt().clamp(min=1e-6) * ((t - hat).abs().amax(1) >= 1)
            return torch.stack(s + [far / normal]).amax(0)
        test = lambda t: self.p(t, hat) > alpha
        cols = [q for k in self.kinds for q in self.cols[k]]
        theta = accepted(largest_statistic, test, [theta, hat], cols, runs=6)
        if theta is None:
            return None
        out = {}
        for k in self.kinds:
            own, others = self.cols[k], [j for j in self.kinds if j != k]
            rest = [q for j in others for q in self.cols[j]]

            def accept(x, last, runs=2):
                a, b = (theta if last is None else last).clone(), theta.clone()
                a[own] = b[own] = x
                return accepted(largest_statistic, test, [a, self.best(others, b)] if others else [a], rest, runs) if rest else (a if test(a) else None)
            ways = [torch.tensor([np.cos(a), np.sin(a)]).to(theta) for a in np.arange(8) * np.pi / 4] if len(own) == 2 else [torch.ones(1).to(theta), -torch.ones(1).to(theta)]
            zero = accept(torch.zeros(len(own)).to(theta), None, 6) is not None           # certified: no accepted hypothesis has the size zero
            out[k] = dict(at=theta[own].tolist(), ends=region(accept, theta[own], ways, largest), certified=not zero)
        return out


# ----------------------------------------------------------------------------------------------------------------- the whole audit
class Labels:
    """published masks and the correction found so far: the corrected mask at p is the published one at A p + b (from the image centre)"""

    def __init__(self, masks, device, known=None):
        self.y, self.device = torch.from_numpy(np.ascontiguousarray(masks)).to(device), device
        self.known = None if known is None else torch.from_numpy(np.ascontiguousarray(known)).to(device)
        n, h = self.y.shape[:2]
        self.a, self.b = torch.eye(2, dtype=torch.double).repeat(n, 1, 1), torch.zeros(n, 2, dtype=torch.double)
        t = torch.arange(h, device=device).float() - (h - 1) / 2
        self.grid = torch.stack(torch.meshgrid(t, t, indexing="xy"), -1)

    def correct(self, idx, theta, centre, edge, field=None):
        """take back the error theta; centre (n,2): place of the images from the middle of the acquisition.  Within an image the error is
        a shift and a linear change with the place"""
        t, h = theta.double().cpu(), 1e-3
        s = torch.as_tensor(centre[idx], dtype=torch.double) / edge
        xi = lambda d: (field or Field())(s + torch.tensor(d, dtype=torch.double)) @ t
        move, m = xi([0., 0.]), torch.stack([(xi(d) - xi([-d[0], -d[1]])) / (2 * h * edge) for d in ([h, 0.], [0., h])], 2)
        self.b[idx] = (self.a[idx] @ move[:, :, None])[:, :, 0] + self.b[idx]
        self.a[idx] = self.a[idx] @ (torch.eye(2, dtype=torch.double) + m)

    def get(self, idx):
        """corrected masks and where they are known, both (n,1,h,w)"""
        h = self.y.shape[1]
        a, b = self.a[idx].float().to(self.device), self.b[idx].float().to(self.device)
        q = torch.einsum("nab,hwb->nhwa", a, self.grid) + b[:, None, None]
        lim = (h - 1) / 2
        y = F.grid_sample(self.y[idx][:, None].float(), q / lim, mode="bilinear", padding_mode="zeros", align_corners=True)
        seen = (q.abs() <= lim + 1e-3).all(-1)[:, None].float()
        if self.known is not None:
            k = F.grid_sample(self.known[idx][:, None].float(), q / lim, mode="bilinear", padding_mode="zeros", align_corners=True)
            seen = seen * (k > .99).float()
        return (y > .5).float(), seen


def audit(images, masks, group=None, position=None, block=None, known=None, kinds=KINDS, pieces=None, window=24, steps=300, batch=16,
          alpha=.05, eps=.5, rounds=4, regions=True, exchange=None, seed=0, device=None, tables=None, log=print, watch=None, further=None,
          both=False):
    assert further is None or position is not None, "further kinds of error need positions"
    assert not both or position is not None and further is None, "the exchange test needs positions and knows turns, scales, and shears only"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tables = tables or device
    n, h = images.shape[:2]
    group = np.zeros(n, int) if group is None else np.asarray(group)
    block = np.arange(n) if block is None else np.unique(np.asarray(block), return_inverse=True)[1]
    pieces = pieces or (2 if position is None else 1)
    names = list(dict.fromkeys(group.tolist()))
    centre, edge = np.zeros((n, 2)), {g: h / 2 for g in names}
    if position is not None:
        for g in names:
            q = group == g
            centre[q] = position[q] - (position[q].max(0) + position[q].min(0)) / 2
            edge[g] = np.abs(centre[q]).max()
    scale = np.array([edge[g] for g in group])
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2)
    lab = Labels(masks, device, known)
    use = np.flatnonzero(masks.reshape(n, -1).mean(1) > .005)
    report = []
    for rd in range(rounds):
        torch.manual_seed(seed + rd)
        rng = np.random.default_rng(seed + rd)
        judge = Judge().to(device)
        opt = torch.optim.AdamW(judge.parameters(), 3e-3, weight_decay=1e-4)
        for _ in range(steps):
            i = rng.choice(use, min(batch, len(use)), replace=False)
            y, seen = lab.get(i)
            loss = judge.loss(x[i].float(), y, seen)
            opt.zero_grad()
            loss.backward()
            opt.step()
        judge.eval()
        maps = []
        for i in np.array_split(use, max(1, len(use) // batch)):
            y, seen = lab.get(i)
            c, pc = judge.score_maps(x[i].float(), y, seen, window, pieces)
            maps.append(c.to(tables))
        maps, found_any, rep = torch.cat(maps), False, {}
        for g in names:
            q = np.flatnonzero(group[use] == g)
            i = use[q]
            s = (torch.from_numpy(centre[i]).float().to(tables)[:, None] + (pc[None] if position is None else 0 * pc[None]).to(tables)) / edge[g]
            field = Field(further and further(s[:, 0]))
            t = Tables(maps[q].flatten(0, 1), s.expand(len(i), pieces ** 2, 2).reshape(-1, 2), np.repeat(block[i], pieces ** 2), kinds, field=field)
            ask = position is not None and rd == 0 and (regions if exchange is None else exchange)
            second = Exchange(maps[q, 0], s[:, 0], block[i]) if both or ask else None
            theta, found, p0, p1 = t.find(alpha, eps, second if both else None)
            if watch:
                watch(rd, g, t)
            r = dict(error=theta.tolist(), found=found, p_before=p0, p_after=p1, blocks=t.blocks, edge=float(edge[g]))
            if regions and rd == 0:
                r["regions"] = t.regions(theta, alpha)
            if ask:
                r["exchange"] = second.certificate(theta[:6], alpha)
            rep[g] = r
            log(f"round {rd + 1} {g}: {t.blocks} blocks, p {p0:.3f} -> {p1:.3f}, " + (", ".join(f"{k} {[round(v, 1) for v in theta[t.cols[k]].tolist()]}" for k in found) or "nothing found"))
            if found:
                found_any = True
                lab.correct(np.flatnonzero(group == g), theta, centre, edge[g], field)
        report.append(rep)
        if not found_any:
            break
    del maps
    y, k = zip(*[[v[:, 0].bool().cpu().numpy() for v in lab.get(i)] for i in np.array_split(np.arange(n), max(1, n // 32))])
    return dict(masks=np.concatenate(y), known=np.concatenate(k), rounds=report, judge=judge, map=(lab.a.numpy(), lab.b.numpy()))
