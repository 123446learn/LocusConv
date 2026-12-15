"""R22: adapt Pairs (Profiled) and full Poisson under the frozen R19 schedule.

Training processes may read only the target blocks listed in the inherited roster.
Held-chromosome outcomes are not opened here.
"""
from pathlib import Path
import os, sys, time

WORK = Path(__file__).resolve().parents[1] / "LocusConv_tuning" / "training"
sys.path.insert(0, str(WORK))

from adapt_data import *  # noqa: E402,F403
from study import normalized, read_arrays  # noqa: E402
from model import model, LOSSES, geometry, profiles as predict_profiles, struct_terms  # noqa: E402
from torch.func import functional_call, stack_module_state  # noqa: E402
from types import SimpleNamespace as Obj  # noqa: E402
from itertools import product  # noqa: E402

SOURCE = Path(os.environ["SOURCE_ADAPT"]).resolve()
OUT = Path(os.environ["R22_EXPERIMENT"]).resolve()
DESIGN = Path(__file__).resolve().with_name("BUDGET.md")
assert D.resolve() == SOURCE  # D is inherited from adapt_data / TRANSFER_DIR.

ARMS = ["Profiled", "Poisson"]
SPEC = list(product(ARMS, SEEDS, FOLDS))
m = len(SPEC)
PROFILE_IDS = [i for i, x in enumerate(SPEC) if x[0] == "Profiled"]
POISSON_IDS = [i for i, x in enumerate(SPEC) if x[0] == "Poisson"]
assert m == 18 and len(PROFILE_IDS) == len(POISSON_IDS) == 9
T = lambda a: torch.as_tensor(a, device="cuda")


def matrix(x, I, B):
    z = x.new_zeros((B * 10000,))
    z.scatter_(0, I, x)
    z = z.view(B, 100, 100)
    return z + z.transpose(1, 2)


class Balance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, I, B):
        a = matrix(x.double(), I, B)
        row = a.sum(2)
        active = row > 0
        b = active.double() / torch.sqrt(row.clamp_min(1e-9))
        for _ in range(54):
            r = torch.bmm(a, b.unsqueeze(2)).squeeze(2) * b
            b = b / torch.sqrt(r.clamp_min(.01))
        y = a * b.unsqueeze(2) * b.unsqueeze(1)
        for _ in range(3):
            r = y.sum(2)
            H = y + torch.diag_embed(r + 1 - active.double())
            delta = torch.linalg.solve_ex(H, (r - active.double()).unsqueeze(2))[0].squeeze(2)
            b = b * torch.exp(-delta.clamp(-1, 1))
            y = a * b.unsqueeze(2) * b.unsqueeze(1)
        r = y.sum(2)
        balance_checks.append((r - active.double()).abs().max().detach())
        H = y + torch.diag_embed(r + 1 - active.double())
        v = y.flatten()[I]
        ctx.save_for_backward(x, I, v, H)
        ctx.B = B
        return v

    @staticmethod
    def backward(ctx, g):
        x, I, v, H = ctx.saved_tensors
        u = g * v
        rhs = matrix(u, I, ctx.B).sum(2)
        adj = torch.linalg.solve_ex(H, rhs.unsqueeze(2))[0].squeeze(2)
        co = (adj.unsqueeze(2) + adj.unsqueeze(1)).flatten()[I]
        return ((u - v * co) / x.clamp_min(1e-20)).to(x.dtype), None, None


def window(a, w):
    ix = torch.arange(w, 100 - w, device=a.device)
    z = torch.nn.functional.pad(a.cumsum(2).cumsum(1), (1, 0, 1, 0))
    return z[:, ix + 1, ix + w] - z[:, ix + 1 - w, ix + w] - z[:, ix + 1, ix] + z[:, ix + 1 - w, ix]


def curves(y, I, B, mask):
    a = matrix(Balance.apply(y, I, B), I, B)
    out = []
    for w, (good, count) in zip([10, 20], mask):
        p = torch.log2((window(a, w) / count).clamp_min(1e-9))
        out.append((p - (p * good).sum(1, keepdim=True) / good.sum(1, keepdim=True).clamp_min(1)) * good)
    return out


def kl_rows(r, q):
    """Poisson divergence per row; r may be one-dimensional and contain zeros."""
    r = r.double()
    q = q.double().clamp_min(1e-30)
    return (torch.xlogy(r, r) - r * q.log() - r + q).sum(1)


def endpoint_profile(m0, t):
    """Project each prediction row to the observed weighted endpoint totals.

    The multiplier is solved without gradients and then held fixed. This is the
    envelope-theorem derivative used by the frozen source implementation.
    """
    m0 = m0.double().clamp_min(1e-30)
    A0 = t.A
    y0 = t.totals
    positive = y0 > 0
    # A zero target endpoint is a legitimate boundary case, not a reason to
    # delete the block or add a pseudocount. In the closure of the profiled
    # Poisson problem every edge incident to such an endpoint has fitted rate
    # zero. Solve the finite log-coordinate system on the remaining positive
    # endpoint subgraph and return the exact zero boundary scale elsewhere.
    keep = (A0[:, ~positive].sum(1) == 0) if bool((~positive).any()) else torch.ones(
        A0.shape[0], dtype=torch.bool, device=A0.device)
    A = A0[keep][:, positive]
    y = y0[positive]
    m = m0[:, keep]
    assert A.shape[0] > 0 and A.shape[1] > 0 and float(y.min()) > 0
    with torch.no_grad():
        a = torch.zeros((len(m), A.shape[1]), dtype=torch.float64, device=m.device)
        for _ in range(24):
            u = m * torch.exp(a @ A.T)
            a = a + .5 * torch.log(y[None] / (u @ A).clamp_min(1e-30))
        for _ in range(18):
            u = m * torch.exp(a @ A.T)
            v = u @ A - y[None]
            rel = (v / y[None]).abs().max()
            if float(rel) < 1e-12:
                break
            H = torch.einsum("be,ei,ej->bij", u, A, A)
            delta = torch.linalg.solve_ex(H, v.unsqueeze(2))[0].squeeze(2)
            a = a - delta.clamp(-1., 1.)
        scale = torch.zeros_like(m0)
        scale[:, keep] = torch.exp(a @ A.T)
        u = m0 * scale
        diff = u @ A0 - y0[None]
        denom = torch.where(y0 > 0, y0, torch.ones_like(y0))
        err = (diff / denom[None]).abs().max()
    profile_checks.append(err.detach())
    return scale.detach(), err


balance_checks = []
profile_checks = []


class Net(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.src = net

    def forward(self, node, ij, x, base, av):
        h = torch.cat([self.src.encoder(t) for t in node])
        return self.src(h, ij, x, base, av).exp()


def forward(params, node, ij, x, base, av):
    def each(p, a, b):
        return functional_call(master, p, (node, ij, a, b, av))
    return torch.vmap(each)(params, x.repeat(m // 3, 1, 1), base.repeat(m // 3, 1))


def bands(d):
    return np.searchsorted([6, 12, 18, 38], d)


def inputdata(st, c):
    f = SOURCE / "normal" / f"{st}_{c}.npz"
    assert sha(f) == pins["normal"][st + "_" + c]["out"]
    a = Obj(**read_arrays(f))
    a.d = a.pp[:, 1] - a.pp[:, 0]
    a.bs = a.pp[:, 0] // 100
    return a


def makeblock(st, j, b, a):
    f = SOURCE / "labels" / f"{st}_{j}_{b}.npz"
    assert sha(f) == pins["labels"][st + "_" + j]["files"][f.name]
    z = Obj(**read_arrays(f))
    u = np.where(a.bs == b)[0]
    assert np.array_equal(a.pp[u] - 100 * b, z.ij)
    low = min(max(100 * b - 2, 0), len(a.node) - 104)
    assert 0 <= low <= 100 * b
    d = a.d[u]
    band = bands(d)
    wt = 1. / (4 * np.bincount(band)[band])
    assert abs(wt.sum() - 1) < 1e-9
    v = a.valid[b * 100:b * 100 + 100]
    I = z.ij[:, 0] * 100 + z.ij[:, 1]
    mat = np.zeros((1, 100, 100))
    mat.ravel()[I] = 1
    mat += mat.transpose(0, 2, 1).copy()
    masks = []
    for w, y0 in [(10, z.y10), (20, z.y20)]:
        ix = np.arange(w, 100 - w)
        p = np.pad(mat.cumsum(2).cumsum(1), ((0, 0), (1, 0), (1, 0)))
        n = (p[:, ix + 1, ix + w] - p[:, ix + 1 - w, ix + w] - p[:, ix + 1, ix] + p[:, ix + 1 - w, ix]).ravel()
        ok = v[ix] & (n >= .66 * (w * w - 3)) & np.isfinite(y0[ix])
        yy = np.zeros(len(ix))
        if ok.any():
            yy[ok] = y0[ix][ok] - y0[ix][ok].mean()
        masks.append((ok, np.maximum(n, 1), yy))
    r = wt * z.ct
    endpoint = np.zeros((len(z.ij), 100), dtype=np.float64)
    endpoint[np.arange(len(z.ij))[:, None], z.ij] = 1.
    endpoint = endpoint[:, endpoint.any(0)]
    totals = endpoint.T @ r
    assert len(totals) > 0 and np.isfinite(totals).all() and totals.max() > 0
    t = Obj(
        node=T(a.node[low:low + 104]), ij=T(a.pp[u] - low),
        x=T(np.stack([normalized(a.x[u], ctx[k]) for k in FOLDS])),
        av=T(a.av[u]), base=T(np.stack([ctx[k]["log_cpm"][d].astype("f") for k in FOLDS])),
        masks=masks, I=I, wt=T(wt * float(z.depth)), r=T(r),
        A=T(endpoint), totals=T(totals), n=len(d), zero=[int(ok.sum()) for ok, _, _ in masks],
        raw_count=float(z.ct.sum()), zero_endpoints=int(np.sum(totals <= 0)),
        b=b, chrom=j
    )
    return t


def batch(ts):
    B = len(ts)
    node = [t.node for t in ts]
    ij = torch.cat([t.ij + 104 * i for i, t in enumerate(ts)])
    x = torch.cat([t.x for t in ts], dim=1)
    base = torch.cat([t.base for t in ts], dim=1)
    av = torch.cat([t.av for t in ts])
    single = np.concatenate([t.I + 10000 * i for i, t in enumerate(ts)])
    idx = T((single[None] + np.arange(m)[:, None] * 10000 * B).ravel())
    mask, tar = [], []
    for h in (0, 1):
        ok, n, y0 = [T(np.stack(a)) for a in zip(*(t.masks[h] for t in ts))]
        mask.append((ok.repeat(m, 1), n.repeat(m, 1)))
        tar.append(y0)
    return (node, ij, x, base, av), idx, mask, tar


def count_losses(q, ts):
    rows = []
    for t, pred in zip(ts, q.double().split([t.n for t in ts], dim=1)):
        weighted = pred * t.wt
        losses = weighted.new_zeros(m)
        losses[POISSON_IDS] = kl_rows(t.r[None], weighted[POISSON_IDS])
        scale, _ = endpoint_profile(weighted[PROFILE_IDS], t)
        losses[PROFILE_IDS] = kl_rows(t.r[None], weighted[PROFILE_IDS] * scale)
        rows.append(losses)
    return torch.stack(rows).mean(0)


def lossfn(q, ts, idx, mask, tar):
    B = len(ts)
    curve = curves(q.flatten(), idx, B * m, mask)
    sl = 0.
    for (ok, _), a, y0 in zip(mask, curve, tar):
        e = a.view(m, B, -1) - y0
        ok0 = ok[:B]
        use = ok0[:, 1:] & ok0[:, :-1]
        u = (e ** 2).sum(2) / ok0.sum(1).clamp_min(1)
        v = ((e.diff(dim=2) ** 2) * use).sum(2) / use.sum(1).clamp_min(1)
        sl = sl + .25 * (u * alpha[:, None] + v * beta[:, None])
    return sl.mean(1) + gamma * count_losses(q, ts)


def schedule(num):
    rng = np.random.default_rng(20261215)
    z = []
    while len(z) < 288:
        z += rng.permutation(num).tolist()
    return np.array(z[:288]).reshape(96, 3)


@torch.no_grad()
def replay(p, a):
    out = {}
    for i, (arm, s, k) in enumerate(SPEC):
        n = master.src
        n.load_state_dict({key[4:]: v[i] for key, v in p.items()})
        h = n.encoder(T(a.node))
        x = a.data[k]
        z = []
        for j in range(0, len(a.pp), 24576):
            u = slice(j, j + 24576)
            z.append(n(h, a.edges[u], x[0][u], x[1][u], a.avail[u]).exp())
        y0 = torch.cat(z).cpu().numpy()
        assert np.isfinite(y0).all() and (y0 > 0).all()
        out.setdefault(f"{arm}_s{s}", []).append(y0)
    return {k: np.mean(v, 0, dtype="d") for k, v in out.items()}


def guard():
    def restrict(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        f = Path(os.fsdecode(args[0]))
        if f.name.startswith(("Yn_", "target_", "response_")) or "5858334" in f.name or f.name == "target.npy" or f.parent.name in ("evaluation", "scored"):
            raise PermissionError(f)
        if f.parent.name == "labels":
            if f not in allowed:
                raise PermissionError(f)
            opened.add(f)
    sys.addaudithook(restrict)


def proofcheck(ts, p, q, obj):
    errs = []
    for h in [PROFILE_IDS[0], POISSON_IDS[0]]:
        n = master.src
        n.load_state_dict({key[4:]: v[h] for key, v in p.items()})
        vals = []
        for t, out0 in zip(ts, q[h].split([t.n for t in ts])):
            a = normal[t.chrom]
            ids = np.where(a.bs == t.b)[0]
            qp = n(n.encoder(T(a.node)), T(a.pp[ids]), t.x[0], t.base[0], t.av).exp()
            errs.append(float((qp - out0).abs().max().detach()))
            v = a.valid[t.b * 100:t.b * 100 + 100]
            geo = geometry(a.pp[ids] - t.b * 100, v, "cuda")
            pred = predict_profiles(qp, geo)
            target = {}
            for w, (ok, _, y0) in zip((10, 20), t.masks):
                if len(geo["scales"][w]["ids"]) != sum(ok):
                    break
                yy = T(y0[ok])
                ix = geo["scales"][w]["slope"]
                target[w] = yy, yy[ix + 1] - yy[ix]
            if len(target) < 2:
                break
            u, b = struct_terms(pred, target)
            weighted = t.wt * qp.double()
            if SPEC[h][0] == "Poisson":
                pixel = kl_rows(t.r[None], weighted[None])[0]
            else:
                scale, margin = endpoint_profile(weighted[None], t)
                pixel = kl_rows(t.r[None], weighted[None] * scale)[0]
                mm = weighted.detach().clone().requires_grad_(True)
                sc, _ = endpoint_profile(mm[None], t)
                uu = mm[None] * sc
                chk = kl_rows(t.r[None], uu)[0]
                gg = torch.autograd.grad(chk, mm)[0]
                errs.append(float(((gg * mm - (uu[0] - t.r)).norm() / (uu[0] - t.r).norm().clamp_min(1e-12)).detach()))
                errs.append(float(margin))
            vals.append(.5 * (u * alpha[h] + b * beta[h]) + gamma[h] * pixel)
        if len(vals) == len(ts):
            errs.append(float(abs(torch.stack(vals).mean() - obj[h])))
    assert max(errs) < 2e-5, errs
    return errs


def fit(st, c):
    global master, ctx, alpha, beta, gamma, pins, allowed, opened, normal
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    pins = J(SOURCE / "DATA.json")
    assert pins["source"] == sha(M / "LOCK.json")
    assert pins["plan"] == sha(WORK / "adapt_design.md")
    assert pins["roster"] == sha(SOURCE / "roster.json")
    allowed, opened = set(), set()
    guard()
    name = st + "_" + c
    seq = [tuple(r) for r in J(SOURCE / "roster.json")[name]]
    assert seq == roster(st, c) and all(k != c for k, _ in seq)
    nets, _ = read_models(lock["weights"], M, ARMS, "cuda")
    params, _ = stack_module_state([Net(nets[key]) for key in SPEC])
    master = Net(model(7).cuda())
    contexts = {k: fold(k) for k in FOLDS}
    ctx = {k: v[1] for k, v in contexts.items()}
    scal = []
    for _, _, k in SPEC:
        cfg = contexts[k][0]
        w, d, e = cfg["structure_used"]
        scal.append([w / d, w / e, cfg["pixel_scale"][LOSSES[1]]])
    alpha, beta, gamma = T(np.array(scal)).T
    normal = {j: inputdata(st, j) for j in CH}
    a = normal[c]
    a.edges = T(a.pp)
    a.avail = T(a.av)
    a.data = {k: (T(normalized(a.x, ctx[k])), T(ctx[k]["log_cpm"][a.d].astype("f"))) for k in FOLDS}
    frozen = replay(params, a)
    f = M / (name + ".npz")
    assert sha(f) == lock["predictions"][f.name]
    with np.load(f) as z:
        zeroerr = max(float(abs(pred - z[key]).max()) for key, pred in frozen.items())
    print("checkpoint verification", name, zeroerr, flush=True)
    assert zeroerr < 2e-5
    prog = sha(Path(__file__))
    order_tags = [x for x in os.environ.get("R22_BUDGETS", "all,10,30,120").split(",") if x]
    assert set(order_tags).issubset(budgets) and len(order_tags) == len(set(order_tags))
    for tag in order_tags:
        n = budgets[tag]
        start = time.time()
        out = OUT / "fits" / name / tag
        out.mkdir(parents=True, exist_ok=True)
        rec = out / "done.json"
        if rec.exists():
            a1 = J(rec)
            assert a1["train"] == prog and a1["source_data"] == sha(SOURCE / "DATA.json")
            assert a1["weights"] == sha(out / "states.pt") and a1["pred"] == sha(out / "pred.npz")
            print(name, tag, "verified", flush=True)
            continue
        # Each budget is an independent, auditable run from the source weights.
        # Clear the per-process read log and reload exactly this budget's roster.
        # This is necessary because R22 deliberately runs the full budget first;
        # retaining the full-budget cache would make later small-budget access
        # receipts misleading and would violate the exact-read assertion.
        opened.clear()
        bank = {}
        balance_checks.clear()
        profile_checks.clear()
        ls = seq[:n]
        allowed = {SOURCE / "labels" / f"{st}_{j}_{b}.npz" for j, b in ls}
        for j, b in ls:
            bank[j, b] = makeblock(st, j, b, normal[j])
        assert opened == allowed
        ts = [bank[k] for k in ls]
        p = {k: v.detach().clone().requires_grad_() for k, v in params.items()}
        opt = torch.optim.AdamW(p.values(), lr=3e-4, weight_decay=.01, fused=True)
        sched = schedule(len(ts))
        assert set(sched.ravel()) == set(range(len(ts)))
        log = []
        proof = None
        for step, ids in enumerate(sched):
            batch0 = [ts[i] for i in ids]
            args, idx, mask, tar = batch(batch0)
            opt.zero_grad(set_to_none=True)
            q = forward(p, *args)
            obj = lossfn(q, batch0, idx, mask, tar)
            if step == 0:
                proof = proofcheck(batch0, p, q, obj)
            obj.sum().backward()
            norms = torch.stack([v.grad.reshape(m, -1).square().sum(1) for v in p.values()]).sum(0).sqrt()
            clip = (1. / (norms + 1e-6)).clamp_max(1)
            for v in p.values():
                v.grad.mul_(clip.reshape((m,) + (1,) * (v.ndim - 1)))
            opt.step()
            log.append(torch.stack((obj.detach(), norms.detach())))
            if step in [0, 47, 95]:
                print(name, tag, step + 1, round(time.time() - start, 1), float(obj.mean().detach()), flush=True)
        log = torch.stack(log).cpu().numpy()
        berr = float(torch.stack(balance_checks).max())
        perr = float(torch.stack(profile_checks).max())
        assert berr < 1e-8 and perr < 1e-8 and np.isfinite(log).all() and np.all(np.max(log[:, 1], axis=0) > 0)
        state = out / "states.pt"
        torch.save({k: v.detach().cpu() for k, v in p.items()}, state)
        p2 = torch.load(state, map_location="cuda", weights_only=True)
        assert all(torch.equal(v, p2[k]) for k, v in p.items())
        change = {k: (p2[k] - v).flatten(1).norm(dim=1).tolist() for k, v in params.items()}
        for group in ("encoder", "decoder", "profile_head"):
            assert np.stack([v for k, v in change.items() if group in k]).sum(0).min() > 0
        pred = replay(p2, a)
        np.savez(out / "pred.npz", **pred)
        write(rec, dict(
            name=name, budget=tag, spec=SPEC, train=prog, design=sha(DESIGN),
            source_data=sha(SOURCE / "DATA.json"), source_roster=sha(SOURCE / "roster.json"),
            start=start, end=time.time(), roster=ls, schedule=sched.tolist(),
            reference_centers=[t.zero for t in ts], access=sorted(f.name for f in opened),
            counts=int(round(sum(t.raw_count for t in ts))),
            weighted_target_sum=float(sum(float(t.r.sum()) for t in ts)),
            zero_endpoint_blocks=int(sum(t.zero_endpoints > 0 for t in ts)),
            zero_endpoint_total=int(sum(t.zero_endpoints for t in ts)),
            pairs=sum(t.n for t in ts),
            weights=sha(state), pred=sha(out / "pred.npz"), zeroerr=zeroerr,
            proof=proof, balance_error=berr, endpoint_error=perr, change=change, trace=log.tolist()
        ))
        print("locked", name, tag, len(ts), berr, perr, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    fit(sys.argv[1], sys.argv[2])
