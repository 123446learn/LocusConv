import numpy as np
class FoldData:

    def features(self, c, ij, no_protein=False):
        ij = np.sort(np.asarray(ij), axis=1)
        i, j = ij.T
        d = j - i
        n = len(self.node[c])
        a = self.arrays[c]['normal']
        node = self.node[c]
        p = self.protein[c]
        cov = node[:, 66:72]
        prefix = np.vstack([np.zeros((1, 6)), np.cumsum(p * cov, axis=0, dtype=np.float64)])
        cp = np.vstack([np.zeros((1, 6)), np.cumsum(cov, axis=0, dtype=np.float64)])
        den = cp[j + 1] - cp[i]
        interval = (prefix[j + 1] - prefix[i]) / np.maximum(den, 1e-08)
        interval_coverage = den / (d + 1)[:, None]
        x, y = (node[i].copy(), node[j].copy())
        if no_protein:
            x[:, :72] = 0
            y[:, :72] = 0
            interval[:] = 0
            interval_coverage[:] = 0
        patch = np.stack([a[np.clip(i + di, 0, n - 1), np.clip(j + dj, 0, n - 1)] for di in [-1, 0, 1] for dj in [-1, 0, 1]], axis=1)
        z = np.log1p(a[i, j])
        enrich = np.log(a[i, j] + 1e-08) - np.log(self.e0[d])
        w = np.clip((50 - d) / 20, 0, 1)
        extra = np.column_stack([np.log1p(d) / 10, 1 / (1 + d), w, z, enrich, np.log1p(patch), interval, interval_coverage]).astype(np.float32)
        return np.concatenate([x + y, np.abs(x - y), x * y, extra], axis=1).astype(np.float32)

    def graph(self, c, coarse=False):
        key = (c, coarse)
        if key in self.edges:
            return self.edges[key]
        a = self.arrays[c]['coarse' if coarse else 'normal']
        n = len(a)
        valid = self.arrays[c]['valid']
        if coarse:
            valid = np.pad(valid, (0, n * 4 - len(valid))).reshape(n, 4).any(axis=1)
        offsets = [-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16] if not coarse else [-2, -1, 0, 1, 2]
        ix = np.arange(n)
        linear = np.clip(ix[:, None] + offsets, 0, n - 1)
        bands = [(2, 10), (10, 25), (25, 51)] if not coarse else [(1, 10), (10, 50), (50, 200), (200, n)]
        chosen = []
        for lo, hi in bands:
            dst = np.abs(ix[:, None] - ix[None, :])
            mask = (dst >= lo) & (dst < hi) & valid[None, :]
            base = self.e0[np.minimum(dst * (4 if coarse else 1), len(self.e0) - 1)] * (16 if coarse else 1)
            score = np.where(mask, a / (base + 1e-08), -1)
            k = min(4, n)
            idx = np.argpartition(score, -k, axis=1)[:, -k:]
            good = np.take_along_axis(score, idx, axis=1) >= 0
            idx = np.where(good, idx, ix[:, None])
            chosen.append(idx)
        contact = np.concatenate(chosen, axis=1)
        protein = np.clip(ix[:, None] + [-20, -10, -4, -1, 0, 1, 4, 10, 20], 0, n - 1)
        result = []
        for edge in [linear, contact, protein]:
            dist = np.abs(ix[:, None] - edge)
            base = self.e0[np.minimum(dist * (4 if coarse else 1), len(self.e0) - 1)] * (16 if coarse else 1)
            weight = np.log1p(a[ix[:, None], edge] / (base + 1e-08))
            ok = valid[edge] & valid[:, None]
            ok |= edge == ix[:, None]
            result.append((edge.astype(np.int64), np.stack([np.log1p(dist) / 10, weight], axis=-1).astype(np.float32), ok))
        self.edges[key] = result
        return result
