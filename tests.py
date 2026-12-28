"""python tests.py: the two properties the exact test rests on, and the program on synthetic scenes with known errors"""
import numpy as np
import torch
from reversal_audit import audit, bends, Field, Judge, COLS
from reversal_audit.judge import describe, log_i0
from reversal_audit.reading import columns


def scenes(n, h=160, seed=0):
    """dark blobs of random shape on a noisy background"""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :h]
    masks = np.zeros((n, h, h), np.uint8)
    for m in masks:
        for _ in range(12):
            c, a, s = r.uniform(0, h, 2), r.uniform(0, np.pi), r.uniform(5, 11, 2)
            u, v = (x - c[0]) * np.cos(a) + (y - c[1]) * np.sin(a), -(x - c[0]) * np.sin(a) + (y - c[1]) * np.cos(a)
            m[(u / s[0]) ** 2 + (v / s[1]) ** 2 < 1] = 1
    images = np.clip(170 - 60 * masks[..., None] + r.normal(0, 25, masks.shape + (3,)), 1, 255).astype(np.uint8)
    return images, masks


def test_scores_agree_with_the_direct_sum():
    torch.manual_seed(0)
    im, ma = scenes(2)
    x, y = torch.from_numpy(im).permute(0, 3, 1, 2).double(), torch.from_numpy(ma)[:, None].double()
    j = Judge().double()
    j.loss(x, y, torch.ones_like(y))
    j.eval()
    r, rim = 10, 12
    c, _ = j.score_maps(x, y, torch.ones_like(y), r)
    logp, kappa, beta, known = j(x)
    bands, alpha, o = describe(y)
    h, m = x.shape[-1], r + rim
    for vx, vy in ((0, 0), (3, -7), (-10, 10)):
        s = lambda t: torch.roll(t, (vy, vx), (2, 3))             # label moved by (vx, vy): right, down
        ll = ((logp - j.freq.clamp(min=1e-6).log().view(1, 5, 1, 1)) * s(bands)).sum(1, keepdim=True) + kappa * (beta * s(alpha)).sum(1, keepdim=True) - log_i0(kappa) * s(o)
        direct = (ll * known)[:, 0, m:h - m, m:h - m].sum((1, 2))
        assert torch.allclose(direct, c[:, 0, vy + r, vx + r], rtol=1e-9), (vx, vy)


def test_the_judge_does_not_notice_reversals():
    im, ma = scenes(12)
    x, y = torch.from_numpy(im).permute(0, 3, 1, 2).double(), torch.from_numpy(ma)[:, None].double()
    turn = torch.from_numpy(np.random.default_rng(1).random(12) < .5)
    back = lambda t: torch.where(turn[:, None, None, None], t.flip(2, 3), t)
    out = []
    for a, b in ((x, y), (back(x), back(y))):
        torch.manual_seed(0)
        j = Judge().double()
        opt = torch.optim.AdamW(j.parameters(), 3e-3)
        for s in range(20):
            i = np.random.default_rng(s).choice(12, 6, replace=False)
            opt.zero_grad()
            j.loss(a[i], b[i], torch.ones_like(b[i])).backward()
            opt.step()
        j.eval()
        out.append((torch.cat([p.detach().flatten() for p in j.parameters()]), j.score_maps(a, b, torch.ones_like(b), 10)[0][:, 0]))
    (w1, c1), (w2, c2) = out
    c2 = torch.where(turn[:, None, None], c2.flip(1, 2), c2)
    print("weights differ by", float((w1 - w2).norm() / w1.norm()), "scores by", float((c1 - c2).abs().max() / (c1.max() - c1.min())))
    assert (w1 - w2).norm() < 1e-9 * w1.norm()
    assert (c1 - c2).abs().max() < 1e-9 * (c1.max() - c1.min())


def test_known_errors_are_found():
    im, ma = scenes(80, seed=3)
    h = ma.shape[1]
    t = np.arange(h) - (h - 1) / 2
    gx, gy = np.meshgrid(t, t)
    true = np.array([3., -2., 4., 0., 0., -3.])                   # shift right 3, up 2, turn 4, diagonal shear -3 pixels at the edge
    tu, sc, s1, s2 = true[2:] / (h / 2)
    m = np.linalg.inv(np.eye(2) + np.array([[sc + s1, -tu + s2], [tu + s2, sc - s1]]))
    p = np.stack([gx - true[0], gy - true[1]], -1) @ m.T
    ok = np.abs(p).max(-1) <= (h - 1) / 2
    j = np.clip(np.round(p + (h - 1) / 2).astype(int), 0, h - 1)
    wrong = ma[:, j[..., 1], j[..., 0]] * ok
    r = audit(im, wrong, known=np.repeat(ok[None], 80, 0).astype(np.uint8), window=16, steps=80)
    e = r["rounds"][0][0]
    print("true", true, "found", np.round(e["error"], 2), e["found"])
    assert sorted(e["found"]) == ["shear2", "shift", "turn"]
    assert np.abs(np.array(e["error"]) - true).max() < .5
    k = r["known"]
    print("overlap with the right masks before", round(float((wrong & ma).sum() / (wrong | ma).sum()), 3), "after", round(float(((r["masks"] & (ma > 0)) * k).sum() / ((r["masks"] | (ma > 0)) * k).sum()), 3))


def test_exchanges_work_where_scenes_are_one_sided():
    """every object throws a shadow to the left, so a half turn is no symmetry; the labels lie on a layer that is turned and sheared"""
    n, r = 120, np.random.default_rng(5)
    im, ma = scenes(n, seed=5)
    place = r.uniform(-1, 1, (n, 2))
    dark = np.zeros(ma.shape, bool)
    for d in range(1, 9):
        dark[:, :, :-d] |= ma[:, :, d:] > 0
    im = np.where((dark & (ma == 0))[..., None], (im * .55).astype(np.uint8) + 1, im)
    true = np.array([3., -2., 5., 0., 0., -4.])
    e = [torch.from_numpy(place).float(), torch.from_numpy(true).float()]
    xi = np.round(torch.einsum("nap,p->na", columns(e[0]), e[1]).numpy()).astype(int)
    wrong = np.stack([np.roll(m, (v[1], v[0]), (0, 1)) for m, v in zip(ma, xi)])
    known = np.stack([np.roll(np.pad(np.ones((136, 136), np.uint8), 12), (v[1], v[0]), (0, 1)) for v in xi])
    keep = {}
    r = audit(im, wrong, position=place * 2000, known=known, window=24, steps=120, rounds=1, regions=False, exchange=True, both=True, watch=lambda rd, g, t: keep.update(t=t))
    x = r["rounds"][0][0]
    c = x["exchange"]
    t = keep["t"]
    p = t.test(torch.tensor(true).to(t.c).float())[0]
    print("reversal rejects the right sizes, p", round(p, 3), "| exchange", {k: [round(q, 1) for q in v] for k, v in c["regions"].items()}, "certified", c["certified"], "p for none", round(c["p_none"], 3))
    assert sorted(x["found"]) == ["shear2", "shift", "turn"]
    assert all(a <= v <= b for (a, b), v in zip(c["regions"].values(), true[2:]))
    assert {"turn", "shear2"} <= set(c["certified"])


def test_further_kinds_of_error_can_be_added():
    """the layer is shifted and bent, and a wave runs through it; the audit is told which kinds are possible"""
    n, r = 120, np.random.default_rng(6)
    im, ma = scenes(n, seed=6)
    place = r.uniform(-1, 1, (n, 2))
    wave = lambda places: dict(bends(places), wave=lambda s: torch.stack([torch.sin(6.28 * s[:, :1]), 0 * s[:, :1]], 1))
    true = np.r_[3., -2., 0., 0., 0., 0., 0., 0., 0., 0., -1., 4., 3.]                      # bend22 by (-1, 4) pixels, wave by 3
    middle = (place.max(0) + place.min(0)) / 2
    s = torch.from_numpy((place - middle) / np.abs(place - middle).max())
    xi = np.round((Field(wave(s))(s) @ torch.from_numpy(true)).numpy()).astype(int)
    wrong = np.stack([np.roll(m, (v[1], v[0]), (0, 1)) for m, v in zip(ma, xi)])
    known = np.stack([np.roll(np.pad(np.ones((136, 136), np.uint8), 12), (v[1], v[0]), (0, 1)) for v in xi])
    e = audit(im, wrong, position=place * 2000, known=known, window=24, steps=120, rounds=1, regions=False, exchange=False, further=wave)["rounds"][0][0]
    print("true", true.tolist(), "found", np.round(e["error"], 1).tolist(), e["found"])
    assert sorted(e["found"]) == ["bend22", "shift", "wave"]
    assert np.abs(np.array(e["error"]) - true).max() < .5


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok:", n[5:].replace("_", " "), flush=True)
