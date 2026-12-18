import builtins
import numpy as np


class Reporter:
    def __init__(self, out, max_rows=None):
        out.mkdir(parents=True, exist_ok=True)
        self.out, self.max_rows = out, max_rows
        self.log = open(out / "results.txt", "w", encoding="utf-8")

    def say(self, *args):
        builtins.print(*args)
        builtins.print(*args, file=self.log)

    def show(self, frame, name=None, digits=2, max_rows=None):
        """Saves the full table as csv (if name) and prints it rounded (first max_rows rows if a limit is set)."""
        if name:
            frame.to_csv(self.out / name, index=False)
        limit = self.max_rows if max_rows is None else max_rows
        shown = frame if limit is None else frame.head(limit)
        self.say(shown.round(digits).to_string(index=False))
        if limit is not None and len(frame) > limit:
            self.say(f"... {len(frame) - limit} more rows in {name}")

    def require(self, condition, message):
        if not condition:
            self.log.close()
            raise SystemExit("ERROR: " + message)

    def close(self):
        self.log.close()


def safe_divide(num, den, usable):
    """num/den where usable, NaN elsewhere - nothing is silently replaced by zero."""
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=usable)
    return out


def top_k(sim, co, ids, k):
    """Positions of the k largest positive similarities (NaN never qualifies); ties: more co-rated, then smaller id."""
    with np.errstate(invalid="ignore"):
        pos = np.nonzero(sim > 0)[0]
    if len(pos) > k:
        pos = pos[sim[pos] >= np.partition(sim[pos], -k)[-k]]
    return pos[np.lexsort((ids[pos], -co[pos], -sim[pos]))][:k]


def cosine_of(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    return a @ b / (np.sqrt(a @ a) * np.sqrt(b @ b))


def pearson_of(a, b):
    a, b = np.array(a, dtype=float) - np.mean(a), np.array(b, dtype=float) - np.mean(b)
    return a @ b / (np.sqrt(a @ a) * np.sqrt(b @ b))


def held_out_pairs(role, user_codes, item_codes, data, tpos, m_all):
    """(target index, item code, actual rating) of the validation / test ratings of the target users."""
    tidx = np.full(m_all, -1)
    tidx[tpos] = np.arange(len(tpos))
    pairs = {}
    for which in ("test", "validation"):
        mask = (role == which) & (tidx[user_codes] >= 0)
        pairs[which] = (tidx[user_codes[mask]], item_codes[mask], data["rating"].to_numpy()[mask].astype(float))
    return pairs


class UserCF:
    """User-based CF for the target users: raw cosine ('raw'), mean-centered cosine ('mcs') and Pearson ('pcc')
    on the co-rated items (>= min_co of them), significance weighting, top-k neighbors and predictions.
    R: training ratings (CSR), B: observation matrix, mu: user means of the complete training history."""

    def __init__(self, R, B, mu, tpos, pairs, min_co, k):
        self.R, self.tpos, self.pairs, self.min_co, self.k = R, tpos, pairs, min_co, k
        self.Rc = R.tocsc()
        self.cache = {}
        n_t = len(tpos)
        Rt, Bt = R[tpos], B[tpos]
        R2 = R.multiply(R).tocsr()
        CO = (Bt @ B.T).toarray()
        CO[np.arange(n_t), tpos] = 0
        dot = (Rt @ R.T).toarray()
        nt = (R2[tpos] @ B.T).toarray()
        nn = (Bt @ R2.T).toarray()
        st = (Rt @ B.T).toarray()
        sn = (Bt @ R.T).toarray()
        ok = CO >= min_co
        C = R.copy()
        C.data = C.data - np.repeat(mu, np.diff(R.indptr))
        C2 = C.multiply(C).tocsr()
        mcs_num = (C[tpos] @ C.T).toarray()
        mcs_den = np.sqrt((C2[tpos] @ B.T).toarray() * (Bt @ C2.T).toarray())
        pcc_num = CO * dot - st * sn
        pcc_den = np.sqrt((CO * nt - st ** 2) * (CO * nn - sn ** 2))
        raw_den = np.sqrt(nt * nn)
        self.CO, self.ok = CO, ok
        self.SIM = {"raw": safe_divide(dot, raw_den, ok & (raw_den > 0)),
                    "mcs": safe_divide(mcs_num, mcs_den, ok & (mcs_den > 1e-12)),
                    "pcc": safe_divide(pcc_num, pcc_den, ok & (pcc_den > 0))}
        self.BASE = {"raw": np.zeros(n_t), "mcs": mu[tpos], "pcc": mu[tpos]}
        self.OFF = {"raw": np.zeros(CO.shape), "mcs": np.tile(mu, (n_t, 1)), "pcc": np.divide(sn, CO, out=np.zeros(CO.shape), where=CO > 0)}
        for name in self.SIM:
            self.SIM[name][~ok] = np.nan

    def disc(self, name, beta):
        """Similarity after significance weighting DS = min(n / beta, 1) (beta=None -> unchanged)."""
        return self.SIM[name] if beta is None else self.SIM[name] * np.minimum(self.CO / beta, 1)

    def run(self, name, beta, k, which, cmin=None):
        """(predictions, neighbors used, neighbor lists) for the validation or test requests; cmin = hard co-rated threshold."""
        cmin = self.min_co if cmin is None else cmin
        key = (name, beta, k, which, cmin)
        if key not in self.cache:
            S = self.disc(name, beta)
            t_idx, items, _ = self.pairs[which]
            Rc = self.Rc
            pred, used, lists = np.full(len(items), np.nan), np.zeros(len(items), int), [()] * len(items)
            for n, (t, i) in enumerate(zip(t_idx, items)):
                v, r = Rc.indices[Rc.indptr[i]:Rc.indptr[i + 1]], Rc.data[Rc.indptr[i]:Rc.indptr[i + 1]]
                s, c = S[t, v], self.CO[t, v]
                if cmin > self.min_co:
                    s = np.where(c >= cmin, s, np.nan)
                sel = top_k(s, c, v, k)
                if len(sel):
                    pred[n] = self.BASE[name][t] + (s[sel] * (r[sel] - self.OFF[name][t, v[sel]])).sum() / s[sel].sum()
                    used[n], lists[n] = len(sel), tuple(v[sel])
            self.cache[key] = (pred, used, lists)
        return self.cache[key]

    def lists_for(self, name, beta):
        """Top-k positively similar neighbors of every target user."""
        S = self.disc(name, beta)
        ids = np.arange(self.R.shape[0])
        return [list(top_k(S[t], self.CO[t], ids, self.k)) for t in range(len(self.tpos))]

    def common(self, t, v):
        """Co-rated books and the two users' ratings on them (target index t, user row v)."""
        a, b = self.R.getrow(self.tpos[t]), self.R.getrow(v)
        ra, rb = dict(zip(a.indices, a.data)), dict(zip(b.indices, b.data))
        shared = sorted(set(ra) & set(rb))
        return shared, np.array([ra[x] for x in shared]), np.array([rb[x] for x in shared])
