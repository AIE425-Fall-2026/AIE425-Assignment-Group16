"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2, Part 1: User-Based CF: When Similarity Becomes Misleading

Student ID : 223102556
Full name  : Judy Amr
Track      : AIS

And a Controbution of the Whole Group 
Reem Ahmed A20000375 AIE
Mirna Walid 223104705 AIS
"""
import builtins
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / "dataset" / "ratings.csv").exists()), None)
if ROOT is None:
    raise SystemExit("ERROR: dataset/ratings.csv was not found in any parent folder of this script")
K = 10
KS = [5, 10, 20, 40]
BETAS = [5, 10, 20, 40]
MIN_CO = 2
SUBSTANTIAL = 4
MEAS = ["raw", "mcs", "pcc"]
NAME = {"raw": "raw cosine", "mcs": "mean-centered cosine", "pcc": "Pearson"}
OUT = ROOT / "results" / "section 2 results"
OUT.mkdir(parents=True, exist_ok=True)
log = open(OUT / "results.txt", "w", encoding="utf-8")


def say(*args):
    builtins.print(*args)
    builtins.print(*args, file=log)


def show(frame, name=None, digits=2):
    if name:
        frame.to_csv(OUT / name, index=False)
    say(frame.round(digits).to_string(index=False))


def require(condition, message):
    if not condition:
        log.close()
        raise SystemExit("ERROR: " + message)


setup_candidates = [
    ROOT / "results" / "section 1 results" / "shared_setup",
    ROOT / "results" / "section1 results" / "shared_setup",
    ROOT / "results" / "section_1_results" / "shared_setup",
]
setup_dir = next((d for d in setup_candidates if (d / "split_assignments.csv").exists() and (d / "target_users.csv").exists()), None)
if setup_dir is None:
    for p in ROOT.rglob("shared_setup"):
        if p.is_dir() and (p / "split_assignments.csv").exists() and (p / "target_users.csv").exists():
            setup_dir = p
            break
require(setup_dir is not None, "results/section 1 results/shared_setup/ is missing: run the Section 1 Part 2 script first")
split_file = setup_dir / "split_assignments.csv"
target_file = setup_dir / "target_users.csv"
raw = pd.read_csv(ROOT / "dataset" / "ratings.csv")
valid = raw.dropna().loc[lambda d: d["rating"].between(1, 5) & (d["rating"] % 1 == 0)]
data = valid.drop_duplicates(["user_id", "book_id"], keep="last").sort_values(["user_id", "book_id"]).reset_index(drop=True)
split = pd.read_csv(split_file)
targets = pd.read_csv(target_file)
require(len(split) == len(data) and (split["user_id"].to_numpy() == data["user_id"].to_numpy()).all()
        and (split["book_id"].to_numpy() == data["book_id"].to_numpy()).all(), "the Section 1 split does not match the ratings data")
require(len(targets) == 30 and targets["user_id"].is_unique, "the Section 1 target file must contain 30 distinct users")
user_codes, user_ids = pd.factorize(data["user_id"], sort=True)
item_codes, item_ids = pd.factorize(data["book_id"], sort=True)
m_all, n_all = len(user_ids), len(item_ids)
role = split["set"].to_numpy()
tpos = np.searchsorted(user_ids, targets["user_id"].to_numpy())
require((user_ids[tpos] == targets["user_id"].to_numpy()).all(), "a Section 1 target user is not in the ratings data")
tidx = np.full(m_all, -1)
tidx[tpos] = np.arange(30)

train = role == "training"
R = sp.csr_matrix((data["rating"].to_numpy()[train], (user_codes[train], item_codes[train])), shape=(m_all, n_all))
B = R.copy()
B.data[:] = 1.0
Rc = R.tocsc()
mu = np.asarray(R.sum(axis=1)).ravel() / np.asarray(B.sum(axis=1)).ravel()
PAIRS = {}
for which in ("test", "validation"):
    mask = (role == which) & (tidx[user_codes] >= 0)
    PAIRS[which] = (tidx[user_codes[mask]], item_codes[mask], data["rating"].to_numpy()[mask].astype(float))
say(f"Reused Section 1 split and target users: {train.sum():,} training ratings; eligible test requests |E| = {len(PAIRS['test'][1])}, validation requests = {len(PAIRS['validation'][1])}.")
say("Conventions: ratings are never treated as zero; similarities use co-rated items only; a candidate neighbor needs at least "
    f"{MIN_CO} co-rated items; undefined similarities (zero denominator) are NaN and excluded; only neighbors with similarity > 0 who rated the requested book contribute; "
    "k is the maximum number of neighbors; ties are broken by more co-rated items, then smaller user ID; predictions are not clipped.")
say("Equations: raw cosine = sum_P r_up r_vp / (sqrt(sum_P r_up^2) sqrt(sum_P r_vp^2)); pred = sum_v sim*r_vp / sum_v |sim|.")
say("MCS = sum_P (r_up - rbar_u)(r_vp - rbar_v) / (sqrt(sum_P (r_up - rbar_u)^2) sqrt(sum_P (r_vp - rbar_v)^2)), rbar = mean of the user's complete training history; pred = rbar_u + sum_v MCS*(r_vp - rbar_v) / sum_v |MCS|.")
say("Pearson uses the same form with rbar_u, rbar_v replaced by the means over the co-rated items only (pair-specific); pred = rbar_u (complete training mean) + sum_v PCC*(r_vp - rbar_v,common) / sum_v |PCC|.")
say("Discounting: DS = min(n / beta, 1), n = co-rated items; discounted similarity = similarity * DS. MAE = mean |r - r_hat| and RMSE over successful predictions T; coverage = |P| / |E| * 100.")

Rt, Bt = R[tpos], B[tpos]
R2 = R.multiply(R).tocsr()
CO = (Bt @ B.T).toarray()
CO[np.arange(30), tpos] = 0
dot = (Rt @ R.T).toarray()
nt = (R2[tpos] @ B.T).toarray()
nn = (Bt @ R2.T).toarray()
st = (Rt @ B.T).toarray()
sn = (Bt @ R.T).toarray()
ok = CO >= MIN_CO
C = R.copy()
C.data = C.data - np.repeat(mu, np.diff(R.indptr))
C2 = C.multiply(C).tocsr()
mcs_num = (C[tpos] @ C.T).toarray()
mcs_den = np.sqrt((C2[tpos] @ B.T).toarray() * (Bt @ C2.T).toarray())
pcc_num = CO * dot - st * sn
pcc_den = np.sqrt((CO * nt - st ** 2) * (CO * nn - sn ** 2))
raw_den = np.sqrt(nt * nn)
SIM = {
    "raw": np.divide(dot, raw_den, out=np.full(dot.shape, np.nan), where=ok & (raw_den > 0)),
    "mcs": np.divide(mcs_num, mcs_den, out=np.full(dot.shape, np.nan), where=ok & (mcs_den > 1e-12)),
    "pcc": np.divide(pcc_num, pcc_den, out=np.full(dot.shape, np.nan), where=ok & (pcc_den > 0)),
}
BASE = {"raw": np.zeros(30), "mcs": mu[tpos], "pcc": mu[tpos]}
OFF = {"raw": np.zeros(CO.shape), "mcs": np.tile(mu, (30, 1)), "pcc": np.divide(sn, CO, out=np.zeros(CO.shape), where=CO > 0)}
for name in MEAS:
    SIM[name][~ok] = np.nan
say(f"Eligible target-candidate pairs (at least {MIN_CO} co-rated items): {ok.sum():,}; undefined similarities among them - "
    + ", ".join(f"{NAME[n]}: {int((ok & np.isnan(SIM[n])).sum())}" for n in MEAS))


def top(s, c, ids, k):
    pos = np.nonzero(s > 0)[0]
    if len(pos) > k:
        pos = pos[s[pos] >= np.partition(s[pos], -k)[-k]]
    return pos[np.lexsort((ids[pos], -c[pos], -s[pos]))][:k]


def disc(name, beta):
    return SIM[name] if beta is None else SIM[name] * np.minimum(CO / beta, 1)


cache = {}


def run(name, beta, k, which, cmin=MIN_CO):
    key = (name, beta, k, which, cmin)
    if key not in cache:
        S = disc(name, beta)
        t_idx, items, _ = PAIRS[which]
        pred, used, lists = np.full(len(items), np.nan), np.zeros(len(items), int), [()] * len(items)
        for n, (t, i) in enumerate(zip(t_idx, items)):
            v, r = Rc.indices[Rc.indptr[i]:Rc.indptr[i + 1]], Rc.data[Rc.indptr[i]:Rc.indptr[i + 1]]
            s, c = S[t, v], CO[t, v]
            if cmin > MIN_CO:
                s = np.where(c >= cmin, s, np.nan)
            sel = top(s, c, v, k)
            if len(sel):
                pred[n] = BASE[name][t] + (s[sel] * (r[sel] - OFF[name][t, v[sel]])).sum() / s[sel].sum()
                used[n], lists[n] = len(sel), tuple(v[sel])
        cache[key] = (pred, used, lists)
    return cache[key]


def metrics(which, pred, mask=None):
    mask = ~np.isnan(pred) if mask is None else mask
    err = PAIRS[which][2][mask] - pred[mask]
    return {"eligible": len(pred), "predicted": int(mask.sum()), "coverage_%": mask.mean() * 100,
            "MAE": np.abs(err).mean() if mask.any() else np.nan, "RMSE": np.sqrt((err ** 2).mean()) if mask.any() else np.nan}


def lists_for(name, beta):
    S = disc(name, beta)
    return [list(top(S[t], CO[t], np.arange(m_all), K)) for t in range(30)]


def common(t, v):
    a, b = R.getrow(tpos[t]), R.getrow(v)
    ra, rb = dict(zip(a.indices, a.data)), dict(zip(b.indices, b.data))
    shared = sorted(set(ra) & set(rb))
    return shared, np.array([ra[x] for x in shared]), np.array([rb[x] for x in shared])


def cosine_of(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    return a @ b / (np.sqrt(a @ a) * np.sqrt(b @ b))


def pearson_of(a, b):
    a, b = np.array(a, dtype=float) - np.mean(a), np.array(b, dtype=float) - np.mean(b)
    return a @ b / (np.sqrt(a @ a) * np.sqrt(b @ b))


say()
say("CASE STUDY 1 - SIMILARITY RANKING REVERSAL")
G = {n: lists_for(n, None) for n in MEAS}
rows = []
for n in MEAS:
    for t in range(30):
        for rank, v in enumerate(G[n][t], start=1):
            rows.append({"target_user": targets["user_id"][t], "method": NAME[n], "rank": rank, "neighbor_user": user_ids[v],
                         "similarity": SIM[n][t, v], "co_rated": int(CO[t, v])})
say("Top-10 positively similar neighbors per target user and method (all 30 targets):")
show(pd.DataFrame(rows), "case1_top10_neighbors.csv")
overlap = []
for t in range(30):
    row = {"target_user": targets["user_id"][t]}
    for a, b in [("raw", "mcs"), ("raw", "pcc"), ("mcs", "pcc")]:
        row[f"shared_{a}_vs_{b}"] = len(set(G[a][t]) & set(G[b][t]))
        row[f"same_rank_{a}_vs_{b}"] = sum(x == y for x, y in zip(G[a][t], G[b][t]))
    overlap.append(row)
overlap = pd.DataFrame(overlap)
cases = [(overlap["target_user"][t], f"{a} vs {b}", overlap[f"shared_{a}_vs_{b}"][t]) for t in range(30)
         for a, b in [("raw", "mcs"), ("raw", "pcc"), ("mcs", "pcc")] if overlap[f"shared_{a}_vs_{b}"][t] <= SUBSTANTIAL]
cases = pd.DataFrame(cases, columns=["target_user", "methods", "shared_of_10"]).sort_values(["shared_of_10", "target_user"], kind="mergesort")
overlap.to_csv(OUT / "case1_neighbor_overlap_all_targets.csv", index=False)
cases.to_csv(OUT / "case1_ranking_reversal_cases.csv", index=False)
say(f"Substantial change = at most {SUBSTANTIAL} of the 10 neighbors shared between two methods. Cases found: {len(cases)} "
    f"({'at least five, as required' if len(cases) >= 5 else 'FEWER than the five required'}); mean shared neighbors - "
    + ", ".join(f"{a} vs {b}: {overlap[f'shared_{a}_vs_{b}'].mean():.2f}" for a, b in [("raw", "mcs"), ("raw", "pcc"), ("mcs", "pcc")]))
show(cases.head(15))

shown = cases.drop_duplicates("target_user").head(2)
require(len(shown) >= 2, "fewer than two ranking-change cases are available for the detailed examples")
for number, (_, case) in enumerate(shown.iterrows(), start=1):
    t = int(np.where(targets["user_id"].to_numpy() == case["target_user"])[0][0])
    say()
    say(f"DETAILED EXAMPLE {number}: target user {case['target_user']} ({case['methods']}: {case['shared_of_10']} of 10 neighbors shared); "
        f"mean of all {int(B[tpos[t]].sum())} training ratings = {mu[tpos[t]]:.2f}")
    full = {n: list(np.argsort(-np.where(SIM[n][t] > 0, SIM[n][t], -np.inf), kind="mergesort")) for n in MEAS}
    for v in sorted(set(v for n in MEAS for v in G[n][t][:3])):
        books, a, b = common(t, v)
        ca, cb = a - a.mean(), b - b.mean()
        say(f"Neighbor {user_ids[v]}: {len(books)} co-rated books {[int(item_ids[x]) for x in books]}")
        say(f"  target ratings {a.astype(int).tolist()}, neighbor ratings {b.astype(int).tolist()}")
        say(f"  raw cosine = {a @ b:.2f} / ({np.sqrt(a @ a):.2f} * {np.sqrt(b @ b):.2f}) = {SIM['raw'][t, v]:.2f}")
        fmt = lambda x: "undefined (zero denominator)" if np.isnan(x) else f"{x:.2f}"
        say(f"  MCS: target mean {mu[tpos[t]]:.2f}, neighbor mean {mu[v]:.2f}; centered target {np.round(a - mu[tpos[t]], 2).tolist()}, centered neighbor {np.round(b - mu[v], 2).tolist()} -> {fmt(SIM['mcs'][t, v])}")
        say(f"  Pearson: common means {a.mean():.2f} and {b.mean():.2f}; centered target {np.round(ca, 2).tolist()}, centered neighbor {np.round(cb, 2).tolist()} -> {fmt(SIM['pcc'][t, v])}")
        say("  rank among positively similar users: " + ", ".join(f"{n} {full[n].index(v) + 1 if SIM[n][t, v] > 0 else 'not positive'}" for n in MEAS))

say()
say("Prediction performance, k = 10 (test set; E = all eligible requested test predictions):")
preds1 = {n: run(n, None, K, "test")[0] for n in MEAS}
all_pred = np.all([~np.isnan(preds1[n]) for n in MEAS], axis=0)
table1 = []
for n in MEAS:
    full_metrics, common_metrics = metrics("test", preds1[n]), metrics("test", preds1[n], all_pred)
    table1.append({"method": NAME[n], **full_metrics, "MAE_common_pairs": common_metrics["MAE"], "RMSE_common_pairs": common_metrics["RMSE"]})
table1 = pd.DataFrame(table1)
say(f"MAE/RMSE are computed on the evaluated predictions T of each method; *_common_pairs use the {int(all_pred.sum())} test pairs predicted by all three methods.")
show(table1, "case1_performance.csv")

say()
say("Q2.1 - Can raw cosine be close to +1 while Pearson is strongly negative?")
q1 = np.argwhere((SIM["raw"] >= 0.95) & (SIM["pcc"] <= -0.5) & (CO >= 3))
q1 = sorted(q1.tolist(), key=lambda p: (SIM["pcc"][p[0], p[1]], -CO[p[0], p[1]]))
say("Yes. Raw cosine does not remove the means: with all-positive ratings the vectors point in similar directions even when the users rank the books in opposite order. Pearson subtracts the co-rated means, so only the opposite deviations remain.")
say(f"Constructed example: u = (5, 4, 5, 4), v = (4, 5, 4, 5): raw cosine = {cosine_of([5, 4, 5, 4], [4, 5, 4, 5]):.2f}, Pearson = {pearson_of([5, 4, 5, 4], [4, 5, 4, 5]):.2f}.")
say(f"In the data: {len(q1)} target-candidate pairs with at least 3 co-rated books have raw cosine >= 0.95 and Pearson <= -0.5.")
if q1:
    t, v = q1[0]
    books, a, b = common(t, v)
    say(f"Example: target {targets['user_id'][t]} and user {user_ids[v]}, co-rated ratings {a.astype(int).tolist()} vs {b.astype(int).tolist()}: raw cosine {SIM['raw'][t, v]:.2f}, MCS {SIM['mcs'][t, v]:.2f}, Pearson {SIM['pcc'][t, v]:.2f}.")

say()
say("Q2.2 - Does mean-centering always improve prediction accuracy?")
users_t = PAIRS["test"][0]
actual = PAIRS["test"][2]
per_user = pd.DataFrame({"user": users_t[all_pred], **{n: np.abs(actual[all_pred] - preds1[n][all_pred]) for n in MEAS}}).groupby("user").mean()
per_user["user_id"] = targets["user_id"].to_numpy()[per_user.index]
worse = per_user.assign(gap=per_user["mcs"] - per_user["raw"]).query("gap > 0").sort_values("gap", ascending=False)
say("No. On the common test pairs, mean-centered cosine has lower MAE than raw cosine for "
    f"{int((per_user['mcs'] < per_user['raw']).sum())} of {len(per_user)} target users and higher MAE for {len(worse)} users; overall MAE raw {table1['MAE_common_pairs'][0]:.2f}, MCS {table1['MAE_common_pairs'][1]:.2f}, Pearson {table1['MAE_common_pairs'][2]:.2f}.")
if len(worse):
    t = int(worse.index[0])
    say(f"Example: target {worse['user_id'].iloc[0]} (MAE raw {worse['raw'].iloc[0]:.2f}, MCS {worse['mcs'].iloc[0]:.2f}), mean rating {mu[tpos[t]]:.2f}, rating standard deviation "
        f"{np.std(R[tpos[t]].data):.2f}, {int(B[tpos[t]].sum())} training ratings.")
    say(f"Possible reasons: the user's own mean is a noisy baseline when the user's ratings vary little or the history is short, and neighbors' deviations can be small or based on few co-rated books, so adding them to the mean adds noise instead of information; the mean rating of the dataset is high ({data['rating'].mean():.2f}), so raw predictions can already be close to the actual ratings.")

say()
say("Q2.3 - Can changing the similarity measure alter the neighbor ranking without changing the predicted rating?")
lst = {n: run(n, None, K, "test")[2] for n in MEAS}
same = [(a, b, n) for a, b in [("raw", "mcs"), ("raw", "pcc"), ("mcs", "pcc")] for n in range(len(actual))
        if all_pred[n] and lst[a][n] != lst[b][n] and abs(preds1[a][n] - preds1[b][n]) < 0.005]
say("Yes. The prediction is a weighted average of the neighbors' ratings (or deviations); if every contributing neighbor supplies the same value, or only one neighbor contributes, the weights cancel and any reordering leaves the prediction unchanged.")
say("Numerical example: neighbors A and B both rated the book 4; weights (0.9, 0.7) give (0.9*4 + 0.7*4) / 1.6 = 4.00, and the reversed weights (0.7, 0.9) give the same 4.00 although the ranking is reversed.")
say(f"In the data: {len(same)} (pair, method pair) combinations have different ordered neighbor lists but predictions equal within 0.005 (identical neighbor ratings or offsetting differences).")
if same:
    a, b, n = same[0]
    say(f"Example: test pair (target {targets['user_id'][users_t[n]]}, book {item_ids[PAIRS['test'][1][n]]}), {a} vs {b}: predictions {preds1[a][n]:.2f} and {preds1[b][n]:.2f}, neighbors {[int(user_ids[x]) for x in lst[a][n]]} vs {[int(user_ids[x]) for x in lst[b][n]]}.")

say()
say("CASE STUDY 2 - THE DISCOUNT FACTOR")
say("Share of eligible target-candidate pairs with at least beta co-rated books (meaningfulness of beta): "
    + ", ".join(f"beta={b}: {(CO[ok] >= b).mean() * 100:.2f}%" for b in BETAS) + f"; maximum overlap = {int(CO.max())}. All four values are tested.")
rows, repl = [], []
base_lists = G
for n in MEAS:
    for beta in [None] + BETAS:
        v_pred, t_pred = run(n, beta, K, "validation")[0], run(n, beta, K, "test")[0]
        row = {"similarity": NAME[n], "beta": "none" if beta is None else beta}
        row.update({f"val_{k}": v for k, v in metrics("validation", v_pred).items() if k != "eligible"})
        row.update({f"test_{k}": v for k, v in metrics("test", t_pred).items()})
        if beta is not None:
            new_lists = lists_for(n, beta)
            for t in range(30):
                old, new = base_lists[n][t], new_lists[t]
                repl.append({"similarity": NAME[n], "beta": beta, "target_user": targets["user_id"][t], "replaced_%": len(set(old) - set(new)) / len(old) * 100,
                             "retained_but_reordered": sum(old.index(x) != new.index(x) for x in set(old) & set(new))})
            row["hard_threshold_coverage_%"] = metrics("test", run(n, beta, K, "test", cmin=beta)[0])["coverage_%"]
        rows.append(row)
repl = pd.DataFrame(repl)
repl_summary = repl.groupby(["similarity", "beta"]).agg(mean_replaced=("replaced_%", "mean"), min_replaced=("replaced_%", "min"),
                                                        max_replaced=("replaced_%", "max"), reordered=("retained_but_reordered", "sum")).reset_index()
repl.to_csv(OUT / "case2_neighbor_replacement.csv", index=False)
say("Neighbors replaced in the top-10 lists after discounting (percent, mean over the 30 targets; per-target values in case2_neighbor_replacement.csv):")
show(repl_summary)

best = {}
for n in MEAS:
    vm = np.all([~np.isnan(run(n, b, K, "validation")[0]) for b in BETAS], axis=0)
    mae = {b: metrics("validation", run(n, b, K, "validation")[0], vm)["MAE"] for b in BETAS}
    best[n] = min(BETAS, key=lambda b: (round(mae[b], 12), b))
    say(f"Validation MAE on the {int(vm.sum())} validation pairs predicted for every beta - {NAME[n]}: " + ", ".join(f"beta={b}: {mae[b]:.2f}" for b in BETAS) + f" -> best beta = {best[n]}")
say("Selection criterion: the beta with the lowest validation MAE on the validation pairs predicted under all four betas (ties: smaller beta); the test set was not used for selection.")
res2 = pd.DataFrame(rows)
res2["selected_on_validation"] = [r["beta"] == best[next(k for k in MEAS if NAME[k] == r["similarity"])] for r in rows]
for n in MEAS:
    mask = np.all([~np.isnan(run(n, b, K, "test")[0]) for b in [None] + BETAS], axis=0)
    for beta in [None] + BETAS:
        mm = metrics("test", run(n, beta, K, "test")[0], mask)
        res2.loc[(res2["similarity"] == NAME[n]) & (res2["beta"] == ("none" if beta is None else beta)), ["test_MAE_common_pairs", "test_RMSE_common_pairs"]] = [mm["MAE"], mm["RMSE"]]
say("Results for every threshold (beta = none is the undiscounted baseline); validation columns are used for selection, test columns are for reporting; "
    "*_common_pairs use the test pairs predicted under every setting of that similarity:")
show(res2, "case2_discount_results.csv")

say()
say("Effect of discounting on negative and undefined similarities:")
neg_rows = []
for n in MEAS:
    neg = ok & (SIM[n] < 0)
    for beta in BETAS:
        d = disc(n, beta)[neg]
        neg_rows.append({"similarity": NAME[n], "beta": beta, "negative_pairs": int(neg.sum()), "mean_before": SIM[n][neg].mean(), "mean_after": d.mean(),
                         "mean_abs_before": np.abs(SIM[n][neg]).mean(), "mean_abs_after": np.abs(d).mean(), "became_positive": int((d > 0).sum()),
                         "in_top10_after": int(sum(SIM[n][t, v] < 0 for t in range(30) for v in lists_for(n, beta)[t])),
                         "undefined_pairs": int((ok & np.isnan(SIM[n])).sum())})
show(pd.DataFrame(neg_rows), "case2_negative_similarities.csv")
say("Raw cosine of positive ratings is never negative (0 negative pairs above). Handling: undefined similarities (zero denominator) stay NaN and are never neighbors; only similarities > 0 are selected, so negative similarities are excluded from neighbor selection and prediction both before and after discounting (DS > 0 never changes a sign).")

say()
say("Examples where discounting (the validation-selected beta, k = 10) improves or worsens the test prediction:")
ex = []
for n in MEAS:
    p0, p1 = run(n, None, K, "test")[0], run(n, best[n], K, "test")[0]
    both = ~np.isnan(p0) & ~np.isnan(p1)
    diff = np.where(both, np.abs(actual - p1) - np.abs(actual - p0), np.nan)
    say(f"{NAME[n]} (beta = {best[n]}): improved {int((diff < 0).sum())}, worsened {int((diff > 0).sum())}, unchanged {int((diff == 0).sum())} of {int(both.sum())} pairs predicted both ways.")
    for label, order in [("improved", np.argsort(diff)[:2]), ("worsened", np.argsort(-np.where(np.isnan(diff), -np.inf, diff))[:2])]:
        for i in order:
            if not np.isnan(diff[i]) and ((label == "improved" and diff[i] < 0) or (label == "worsened" and diff[i] > 0)):
                ex.append({"similarity": NAME[n], "beta": best[n], "effect": label, "target_user": targets["user_id"][users_t[i]], "book_id": item_ids[PAIRS["test"][1][i]],
                           "actual": actual[i], "prediction_before": p0[i], "prediction_after": p1[i], "abs_error_before": abs(actual[i] - p0[i]), "abs_error_after": abs(actual[i] - p1[i])})
show(pd.DataFrame(ex), "case2_improved_worsened_examples.csv")

say()
say("Q2.4 - Can discounting reduce the absolute value of a negative similarity while increasing its numerical value?")
say(f"Yes. With DS = min(n / beta, 1) in (0, 1], sim' = sim * DS. Example: sim = -0.80, n = 2, beta = 10: DS = 0.20, sim' = {-0.8 * 0.2:.2f}; |sim| falls from 0.80 to 0.16 while the value rises from -0.80 to -0.16.")
say("Effect on ranking: a poorly supported strongly negative neighbor moves toward 0 and ranks above a well-supported mildly negative one; the sign never changes, so no negative neighbor enters a top-10 list, since only positive similarities are selected "
    f"(in the data: {int(sum(r['became_positive'] + r['in_top10_after'] for r in neg_rows))} negative pairs became positive or entered a top-10 list).")

say()
say("Q2.5 - Why might a larger beta reduce prediction coverage even if it improves the reliability of selected neighbors?")
cov0 = {n: res2[(res2["similarity"] == NAME[n]) & (res2["beta"] == "none")]["test_coverage_%"].iloc[0] for n in MEAS}
say("Multiplicative discounting keeps every positive similarity positive, so coverage stays at the undiscounted level in this implementation (" + ", ".join(f"{NAME[n]} {cov0[n]:.2f}%" for n in MEAS) + "). "
    "Coverage falls when significance weighting is applied as a threshold that removes neighbors with fewer than beta co-rated books: a larger beta leaves fewer neighbors, and a requested book may then have no remaining neighbor who rated it.")
hard = res2[res2["beta"] != "none"][["similarity", "beta", "hard_threshold_coverage_%"]]
say("Test coverage if neighbors with fewer than beta co-rated books are removed:")
show(hard)

say()
say("Q2.6 - Can the optimal beta differ between cosine similarity and Pearson correlation?")
say("Yes. Validation-selected betas: " + ", ".join(f"{NAME[n]} = {best[n]}" for n in MEAS) + ". "
    + ("They differ here. " if len(set(best.values())) > 1 else "They happen to coincide here, but nothing forces this. ")
    + "Raw cosine is high for most pairs because all ratings are positive, whereas Pearson centers on the co-rated means and is undefined for flat rating patterns "
    f"({(ok & np.isnan(SIM['pcc'])).sum() / ok.sum() * 100:.2f}% of eligible pairs here), so the similarity distributions, and the overlap at which each becomes reliable, differ.")

say()
say("Q2.7 - Can a neighbor with lower original similarity become more influential after discounting?")
sa, na, sb, nb_, beta = 0.95, 2, 0.80, 20, 20
da, db = min(na / beta, 1), min(nb_ / beta, 1)
say(f"Yes. Neighbor A: sim {sa:.2f}, n = {na}; neighbor B: sim {sb:.2f}, n = {nb_}; beta = {beta}: DS(A) = {da:.2f}, DS(B) = {db:.2f}; discounted {sa * da:.2f} vs {sb * db:.2f}. "
    f"Weight shares in the prediction: before A {sa / (sa + sb) * 100:.2f}% and B {sb / (sa + sb) * 100:.2f}%; after A {sa * da / (sa * da + sb * db) * 100:.2f}% and B {sb * db / (sa * da + sb * db) * 100:.2f}%.")
say(f"In the data: discounting reordered retained top-10 neighbors in {int((repl['retained_but_reordered'] > 0).sum())} of {len(repl)} (target, similarity, beta) lists.")

say()
say("CASE STUDY 3 - NEIGHBORHOOD SIZE VERSUS PREDICTION QUALITY")
config = {}
for n in MEAS:
    vm = ~np.isnan(run(n, None, K, "validation")[0]) & ~np.isnan(run(n, best[n], K, "validation")[0])
    m0, m1 = metrics("validation", run(n, None, K, "validation")[0], vm)["MAE"], metrics("validation", run(n, best[n], K, "validation")[0], vm)["MAE"]
    config[n] = None if m0 <= m1 else best[n]
    say(f"{NAME[n]}: validation MAE undiscounted {m0:.2f} vs discounted (beta = {best[n]}) {m1:.2f} -> best-performing configuration: {'undiscounted' if config[n] is None else f'beta = {best[n]}'}")
rows3, user_rows = [], []
for n in MEAS:
    preds = {k: run(n, config[n], k, "test") for k in KS}
    fixed = ~np.isnan(preds[KS[0]][0])
    for j, k in enumerate(KS):
        row = {"similarity": NAME[n], "beta": "none" if config[n] is None else config[n], "k": k}
        row.update({f"val_{a}": b for a, b in metrics("validation", run(n, config[n], k, "validation")[0]).items() if a != "eligible"})
        row.update({f"test_{a}": b for a, b in metrics("test", preds[k][0]).items()})
        used = preds[k][1][fixed]
        row.update({"mean_neighbors_used": used.mean(), "pct_pairs_with_fewer_than_k": (used < k).mean() * 100,
                    "pct_pairs_same_neighbors_as_previous_k": (used == preds[KS[j - 1]][1][fixed]).mean() * 100 if j else np.nan})
        rows3.append(row)
    for t in range(30):
        mask = fixed & (users_t == t)
        if mask.any():
            maes = [np.abs(actual[mask] - preds[k][0][mask]).mean() for k in KS]
            user_rows.append({"similarity": NAME[n], "target_user": targets["user_id"][t], "pairs": int(mask.sum()), **{f"MAE_k{k}": m for k, m in zip(KS, maes)},
                              "worse_k5_to_k40": maes[-1] > maes[0], "worse_at_some_increase": any(b > a for a, b in zip(maes, maes[1:]))})
res3, users3 = pd.DataFrame(rows3), pd.DataFrame(user_rows)
say("Neighborhood size comparison (validation columns for the recommendation, test columns for reporting):")
show(res3, "case3_neighborhood_size.csv")
say("Users for whom increasing k worsens prediction accuracy (test MAE on the pairs predicted for every k; full table in case3_user_level.csv):")
users3.to_csv(OUT / "case3_user_level.csv", index=False)
say(users3.groupby("similarity")[["worse_k5_to_k40", "worse_at_some_increase"]].sum().to_string())
show(users3[users3["worse_k5_to_k40"]][["similarity", "target_user", "pairs", "MAE_k5", "MAE_k40"]].head(10))
say("More neighbors do not always give more evidence: coverage is identical for every k (a requested book needs only one positive neighbor who rated it), "
    "and the table shows the mean number of neighbors actually used and the share of predictions where fewer than k neighbors had rated the book or where raising k added no neighbor.")
choice = res3.groupby("k")["val_MAE"].mean()
k_best = min(KS, key=lambda k: (round(choice[k], 12), k))
say(f"Recommendation: k = {k_best}, the neighborhood size with the lowest mean validation MAE over the three configurations (" + ", ".join(f"k={k}: {choice[k]:.2f}" for k in KS)
    + "). Trade-off on the test set - " + "; ".join(f"{NAME[n]}: MAE {res3[(res3['similarity'] == NAME[n]) & (res3['k'] == k_best)]['test_MAE'].iloc[0]:.2f} at k = {k_best} versus "
    f"{res3[(res3['similarity'] == NAME[n]) & (res3['k'] == 5)]['test_MAE'].iloc[0]:.2f} at k = 5 and {res3[(res3['similarity'] == NAME[n]) & (res3['k'] == 40)]['test_MAE'].iloc[0]:.2f} at k = 40" for n in MEAS)
    + "; a larger k costs more similarity lookups per prediction without raising coverage.")

say()
say("Q2.8 - Can discounting reduce the absolute value of a negative similarity while increasing its numerical value? Explain the effect on neighbor ranking.")
say("The printed Q2.8 repeats Q2.4, so the answer is the same: yes (e.g. -0.80 becomes -0.16 with DS = 0.20); the value rises while |sim| falls, such neighbors move toward 0 in a ranking but stay negative and are never selected.")
log.close()
