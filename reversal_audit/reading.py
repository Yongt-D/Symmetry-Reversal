"""Kinds of error as displacements that depend on the place, and reading of the score maps between whole pixels."""
import torch

KINDS = ("shift", "turn", "scale", "shear1", "shear2")
COLS = {"shift": [0, 1], "turn": [2], "scale": [3], "shear1": [4], "shear2": [5]}
STEPS = (1.5, 3., 5., 8., 12., 18., 26.)


def columns(s):
    """(n,2) positions, 1 at the edge -> (n,2,6)"""
    x, y = s[:, 0], s[:, 1]
    o, e = torch.zeros_like(x), torch.ones_like(x)
    return torch.stack([torch.stack(c, 1) for c in ((e, o), (o, e), (-y, x), (x, y), (x, -y), (y, x))], 2)


class Field:
    """displacement of the labels as a linear function of the sizes of the errors, xi(s) = Phi(s) theta: the five kinds above and `further`
    ones, name -> function that turns places (n,2) into columns (n,2,1) or (n,2,2), in pixels for a size of one"""

    def __init__(self, further=None):
        self.further, self.cols, self.width = dict(further or {}), dict(COLS), 6
        for k, f in self.further.items():
            w = f(torch.zeros(1, 2)).shape[2]
            self.cols[k] = list(range(self.width, self.width + w))
            self.width += w

    def __call__(self, s):
        return torch.cat([columns(s)] + [f(s) for f in self.further.values()], 2)


def bends(places):
    """further kinds of error for a layer that is bent: the terms s1^2, s1 s2, s2^2, each to the right and down.  What they share with the five
    kinds at the given places (n,2) is taken off; a size of one moves the unit that moves most by one pixel"""
    low = lambda s: torch.stack([torch.ones_like(s[:, 0]), s[:, 0], s[:, 1]], 1).double()
    high = lambda s: torch.stack([s[:, 0] ** 2, s[:, 0] * s[:, 1], s[:, 1] ** 2], 1).double()
    places = places.double().cpu()
    share = torch.linalg.lstsq(low(places), high(places)).solution
    most = (high(places) - low(places) @ share).abs().amax(0)

    def term(k):
        def column(s):
            q = ((high(s) - low(s) @ share.to(s.device)) / most.to(s.device))[:, k].to(s.dtype)
            o = torch.zeros_like(q)
            return torch.stack([torch.stack([q, o], 1), torch.stack([o, q], 1)], 2)
        return column
    return {"bend11": term(0), "bend12": term(1), "bend22": term(2)}


def neighbours(v, r):
    """v (..., 2) moves -> the 16 whole pixels around them in a map of all moves up to r, and their weights (Keys' cubic
    interpolation; a linear one is not symmetric enough for many images)"""
    v = (v + r).clamp(0, 2 * r - 1e-3)
    i = v.floor()
    f, n = v - i, 2 * r + 1
    w = torch.stack([((2 - f) * f - 1) * f, (3 * f - 5) * f * f + 2, ((4 - 3 * f) * f + 1) * f, (f - 1) * f * f], -1) / 2
    k = (i.long()[..., None] + torch.arange(-1, 3, device=v.device)).clamp(0, n - 1)
    k = (k[..., 1, :, None] * n + k[..., 0, None, :]).flatten(-2)
    return k, (w[..., 1, :, None] * w[..., 0, None, :]).flatten(-2)
