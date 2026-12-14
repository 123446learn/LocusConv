"""Three-level evaluation on the native contact support. All positions are in 25 kb bins."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.signal import find_peaks
from scipy.stats import spearmanr, rankdata

def ice(n, pairs, values, valid):
    i, j = pairs.T
    values = np.asarray(values, np.float64)
    assert np.isfinite(values).all() and (values >= 0).all()
    a = coo_matrix((np.r_[values, values], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    marginal = np.asarray(a.sum(1)).ravel()
    ok = valid & (marginal > 0)
    scale = float(marginal[ok].mean())
    a = a / scale
    b = ok.astype(float)
    for _ in range(100):
        marg = b * (a @ b)
        marg[marg == 0] = 1
        b /= np.sqrt(marg)
    for step in range(1000):
        marg = b * (a @ b)
        nz = marg[marg != 0]
        mean = nz.mean()
        var = nz.var()
        relative = marg / mean
        relative[relative == 0] = 1
        b /= relative
        if var < 1e-05:
            break
    assert var < 1e-05, ('ICE failed convergence', step, var)
    b[~ok] = np.nan
    b /= np.sqrt(mean * scale)
    y = values * b[i] * b[j]
    after = np.nan_to_num(b) * (a * scale @ np.nan_to_num(b))
    nz = after[ok]
    return (y, b, dict(iterations=step + 1, variance=float(var), relative_row_sd=float(nz.std() / nz.mean()), own_scalar_prescale=scale, finite_bins=int(ok.sum()), converged=True))

def diamond(n, pairs, values, w):
    total = np.zeros(n)
    number = np.zeros(n)
    i, j = pairs.T
    d = j - i
    for a in range(w):
        keep = (d - a >= 0) & (d - a < w) & (i + a < n) & np.isfinite(values)
        centers = i[keep] + a
        total += np.bincount(centers, weights=values[keep], minlength=n)
        number += np.bincount(centers, minlength=n)
    theoretical = w * w - 3
    good = (number >= 0.66 * theoretical) & (np.arange(n) >= w - 1) & (np.arange(n) < n - w + 1)
    v = np.divide(total, number, out=np.full(n, np.nan), where=number > 0)
    good &= v > 0
    v[~good] = np.nan
    med = np.nanmedian(v)
    return (np.log2(v / med), number)

def budget_candidates(v, ok, num):
    ids = np.flatnonzero(ok)
    cand = []
    strength = []
    for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
        if len(run) > 2:
            ix, pr = find_peaks(-v[run], prominence=0, distance=4)
            cand.extend(run[ix])
            strength.extend(pr['prominences'])
    cand = np.asarray(cand, int)
    order = np.lexsort((cand, -np.asarray(strength)))
    return np.sort(cand[order[:num]])

def rho(a, b):
    return float(spearmanr(a, b).statistic) if len(a) > 2 and np.ptp(a) > 1e-12 and (np.ptp(b) > 1e-12) else np.nan

def topw(v, f=0.05):
    n = len(v)
    budget = n * f
    if not n:
        return np.zeros(0)
    t = np.sort(v)[::-1][int(np.ceil(budget)) - 1]
    w = (v > t).astype(float)
    eq = v == t
    w[eq] = (budget - w.sum()) / eq.sum()
    assert abs(w.sum() - budget) < 1e-08
    return w

def ap_independent(y, s):
    order = np.argsort(-s, kind='stable')
    a = np.asarray(y, float)[order]
    v = s[order]
    end = np.r_[np.flatnonzero(np.diff(v) != 0), len(v) - 1]
    tp = np.cumsum(a)[end]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (end + 1)) / a.sum())

def toband(n, pp, v):
    a = np.zeros((n, 39), float)
    mask = np.zeros((n, 39), bool)
    d = pp[:, 1] - pp[:, 0]
    a[pp[:, 0], d] = v
    mask[pp[:, 0], d] = True
    return (a, mask)

def neighsum(a):
    n, D = a.shape
    out = np.zeros_like(a)
    for di in range(-3, 4):
        for dj in range(-3, 4):
            dd = dj - di
            r0 = max(0, -di)
            r1 = min(n, n - di)
            d0 = max(0, -dd)
            d1 = min(D, D - dd)
            out[r0:r1, d0:d1] += a[r0 + di:r1 + di, d0 + dd:d1 + dd]
    return out

def ssim_prepare(n, pp, t):
    y, mask = toband(n, pp, t)
    count = neighsum(mask.astype(float))
    ok = count == 49
    my = neighsum(y) / 49
    vy = (neighsum(y * y) / 49 - my * my) * 49 / 48
    L = float(t.max() - t.min())
    assert L > 0
    return (y, mask, ok, my, vy, L)

def ssim_score(n, pp, p, cache, check=False):
    y, mask, ok, my, vy, L = cache
    x, _ = toband(n, pp, p)
    mx = neighsum(x) / 49
    vx = (neighsum(x * x) / 49 - mx * mx) * 49 / 48
    cov = (neighsum(x * y) / 49 - mx * my) * 49 / 48
    c1 = (0.01 * L) ** 2
    c2 = (0.03 * L) ** 2
    ss = (2 * mx * my + c1) * (2 * cov + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    if check:
        from skimage.metrics import structural_similarity
        ids = np.argwhere(ok)
        checks = ids[np.linspace(0, len(ids) - 1, min(5, len(ids))).astype(int)]
        rr, cc = np.mgrid[-3:4, -3:4]
        for i, d in checks:
            xp = x[i + rr, d + cc - rr]
            yp = y[i + rr, d + cc - rr]
            expected = structural_similarity(xp, yp, data_range=L, win_size=7)
            err = abs(expected - ss[i, d])
            assert err < 1e-08, (expected, ss[i, d])
            # Checked against the optional independent implementation.
    return dict(ssim=float(ss[ok].mean()), ssim_centers=int(ok.sum()), ssim_data_range=L)

def corr(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a = a[ok]
    b = b[ok]
    if len(a) < 3 or np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def winok(ids, ok):
    ids = np.asarray(ids, int)
    ids = ids[(ids >= 10) & (ids < len(ok) - 10)]
    return ids[ok[ids[:, None] + np.arange(-10, 11)].all(1)]

def profile(a, ids):
    return a[ids[:, None] + np.arange(-10, 11)]

def depth(a, ids):
    p = profile(a, ids)
    return np.concatenate([p[:, :5], p[:, -5:]], 1).mean(1) - p[:, 10]

def contrast(a, ids):
    p = profile(a, ids)
    return p[:, 8:13].mean(1) - np.concatenate([p[:, :5], p[:, -5:]], 1).mean(1)

def edges(pp, n):
    key = pp[:, 0] * n + pp[:, 1]
    assert (np.diff(key) > 0).all()
    left = []
    right = []
    for di, dj in [(1, 0), (0, 1), (1, 1)]:
        ii = pp[:, 0] + di
        jj = pp[:, 1] + dj
        q = ii * n + jj
        ix = np.searchsorted(key, q)
        safe = np.minimum(ix, len(key) - 1)
        ok = (ix < len(key)) & (key[safe] == q) & (jj < n) & (ii < jj)
        left.append(np.flatnonzero(ok))
        right.append(safe[ok])
    return (np.concatenate(left), np.concatenate(right))

def profiles(n, pp, v, valid, ws=(10, 20)):
    a, _, info = ice(n, pp, v, valid)
    assert info['converged']
    out = {}
    for w in ws:
        idx = np.arange(n) % 100
        out[w] = np.where((idx >= w) & (idx < 100 - w), diamond(n, pp, a, w)[0], np.nan)
    return out

def runs(ok):
    ids = np.flatnonzero(ok)
    return [t for t in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1) if len(t)]

def calls(a, ok):
    return set((int(v) for t in runs(ok & np.isfinite(a)) if len(t) > 2 for v in t[find_peaks(-a[t], distance=4, prominence=0.1)[0]]))

def shift(s, d):
    return {v + j for v in s for j in range(-d, d + 1) if v // 100 == (v + j) // 100}

def safe(a, b):
    return a / b if b else np.nan

def pr(p, t):
    z = len(p & t)
    return dict(calls=len(p), truth=len(t), tp=z, fp=len(p) - z, fn=len(t) - z, precision=safe(z, len(p)), recall=safe(z, len(t)), f1=safe(2 * z, len(p) + len(t)))

def matched(p, t, d):
    a = sorted(p)
    b = sorted(t)
    i = j = hit = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - d:
            i += 1
        elif b[j] < a[i] - d:
            j += 1
        else:
            hit += 1
            i += 1
            j += 1
    return hit

def pear(x, y):
    a = corr(x, y)
    return np.nan if a is None else a

def stats(y, p, N, pp, ss, byd, l, r, meta, ds):
    v = np.log1p(p)
    z = np.log1p(y)
    z0 = np.log1p(N)
    err = v - z
    dist = []
    ap = []
    for d, ix in byd.items():
        u = z[ix]
        x = v[ix]
        high = u > np.quantile(u, 0.9)
        dist.append(pear(x, u))
        ap.append(ap_independent(high, x) if high.any() else np.nan)
        ds.append(dict(**meta, kb=25 * d, pairs=len(ix), r=dist[-1], ap=ap[-1], high_fraction=high.mean()))
    return dict(matrix_pcc=pear(v, z), distance_pcc=np.mean(dist), distance_high_ap=np.mean(ap), matrix_mae=abs(err).mean(), matrix_mse=(err ** 2).mean(), matrix_rmse=np.sqrt(np.mean(err ** 2)), matrix_response_pcc=pear(v - z0, z - z0), matrix_response_rmse=np.sqrt(np.mean((v - z0 - (z - z0)) ** 2)), response_gradient_rmse=np.sqrt(np.mean((err[r] - err[l]) ** 2)), **ssim_score(len(ss[0]), pp, v, ss))

def structural(v, y, no, ok):
    bd = calls(v, ok)
    truth = calls(y, ok)
    nb = calls(no, ok)
    cent = winok(sorted(truth), ok)
    cand = winok(sorted(nb), ok)
    a = depth(y, cent)
    b = depth(v, cent)
    strong = a > 0.1
    tr = contrast(y, cand) - contrast(no, cand)
    pred = contrast(v, cand) - contrast(no, cand)
    shape = np.array([pear(x, t) for x, t in zip(profile(v, cent), profile(y, cent))])
    fixed = set(budget_candidates(v, ok, len(nb)))
    return dict(**pr(bd, truth), tol25_recall=safe(matched(bd, truth, 1), len(truth)), tol50_recall=safe(matched(bd, truth, 2), len(truth)), shape=np.nanmean(shape), n_shape=len(shape), finite_shape=np.isfinite(shape).sum(), n_response=len(cand), response_spearman=rho(pred, tr), response_rmse=np.sqrt(np.mean((pred - tr) ** 2)), response_top20=safe(topw(pred, 0.2) @ topw(tr, 0.2), 0.2 * len(tr)), depth_ratio=safe(b[strong].sum(), a[strong].sum()), depth_error=safe(abs(a[strong] - b[strong]).sum(), a[strong].sum()), fixed_budget_boundary_recall=safe(len(fixed & truth), len(truth)), budget=len(nb), budget_calls=len(fixed), insulation_pcc=pear(v[ok], y[ok]), delta_curve_pcc=pear(v[ok] - no[ok], y[ok] - no[ok]))

def blockprofiles(pp, v, bs, x):
    z = {w: np.full(len(v), np.nan) for w in (10, 20)}
    fail = []
    for block in bs:
        start = 100 * block
        ix = pp[:, 0] // 100 == block
        sl = slice(start, start + 100)
        try:
            a = profiles(100, pp[ix] - start, x[ix], v[sl])
        except AssertionError as e:
            if 'ICE failed' not in str(e):
                raise
            fail.append(int(block))
            continue
        for w in z:
            z[w][sl] = a[w]
    return (z, fail)
