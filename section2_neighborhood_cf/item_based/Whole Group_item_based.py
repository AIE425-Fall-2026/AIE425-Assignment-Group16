"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2, Part 2: Item-Based Collaborative Filtering

Contributors:
    Full name : Mirna Walid
    Student ID: 223104705
    Track     : AIS

    Full name : Judy Amr
    Student ID: 223102556
    Track     : AIS

    Full name : Reem Ahmed
    Student ID: A20000375
    Track     : AIS
"""
import builtins
import json
import os
import time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / 'dataset' / 'ratings.csv').exists()), None)
if ROOT is None:
    raise SystemExit('ERROR: dataset/ratings.csv was not found in any parent folder of this script')
SEED = 425
K = 10
KS = [5, 10, 20, 40]
BETAS = [5, 10, 20, 40]
MIN_CO = 2
N_PER_GROUP = 10
BIG_DIFF = 1.0
CHUNK = 250
MEAS = ['adj', 'raw', 'pcc']
LABEL = {'adj': 'adjusted cosine', 'raw': 'raw cosine', 'pcc': 'Pearson'}
USER_LABEL = {'raw': 'raw cosine', 'mcs': 'mean-centered cosine', 'pcc': 'Pearson'}
OUT = ROOT / 'results' / 'section 2 results' / 'part2_item_based'
FIG = OUT / 'figures'
for folder in (OUT, FIG):
    folder.mkdir(parents=True, exist_ok=True)
log = open(OUT / 'results.txt', 'w', encoding='utf-8')

def say(*args):
    """print to the console and to results.txt"""
    builtins.print(*args)
    builtins.print(*args, file=log)

def show(frame, name=None, digits=2, max_rows=40):
    """save a table as csv (full) and print it rounded to two decimals (first max_rows rows)"""
    if name:
        frame.to_csv(OUT / name, index=False)
    text = frame.round(digits).head(max_rows).to_string(index=False)
    say(text)
    if len(frame) > max_rows:
        say(f'... {len(frame) - max_rows} more rows in {name}')

def require(condition, message):
    if not condition:
        log.close()
        raise SystemExit('ERROR: ' + message)

def beta_name(beta):
    return 'none' if beta is None else int(beta)
data_file = ROOT / 'dataset' / 'ratings.csv'
raw = pd.read_csv(data_file)
bad_rows = ~(raw[['user_id', 'book_id', 'rating']].notna().all(axis=1) & raw['rating'].between(1, 5) & (raw['rating'] % 1 == 0))
valid = raw[~bad_rows]
data = valid.drop_duplicates(['user_id', 'book_id'], keep='last').sort_values(['user_id', 'book_id']).reset_index(drop=True)
user_codes, user_ids = pd.factorize(data['user_id'], sort=True)
item_codes, item_ids = pd.factorize(data['book_id'], sort=True)
m_all, n_all, total = (len(user_ids), len(item_ids), len(data))
n_test_total = round(0.2 * total)
n_val_total = round(0.2 * (total - n_test_total))
split_rng = np.random.default_rng(SEED)
role_code = np.zeros(total, dtype=np.int8)
left_user, left_item = (np.bincount(user_codes).tolist(), np.bincount(item_codes).tolist())
user_list, item_list = (user_codes.tolist(), item_codes.tolist())
for label, quota in ((2, n_test_total), (1, n_val_total)):
    taken = 0
    for idx in split_rng.permutation(total).tolist():
        if taken == quota:
            break
        if role_code[idx] == 0 and left_user[user_list[idx]] > 1 and (left_item[item_list[idx]] > 1):
            role_code[idx] = label
            left_user[user_list[idx]] -= 1
            left_item[item_list[idx]] -= 1
            taken += 1
    require(taken == quota, 'could not reserve the required share of ratings')
role = np.array(['training', 'validation', 'test'], dtype=object)[role_code]
require(np.isin(user_codes[role_code == 2], user_codes[role_code == 0]).all() and np.isin(item_codes[role_code == 2], item_codes[role_code == 0]).all(), 'a test user or test item is missing from the training set')
train_counts = np.bincount(user_codes[role_code == 0], minlength=m_all)
test_counts = np.bincount(user_codes[role_code == 2], minlength=m_all)
eligible_users = np.where((train_counts >= 20) & (test_counts >= 10))[0]
eligible_users = eligible_users[np.argsort(train_counts[eligible_users], kind='mergesort')]
activity_thirds = np.array_split(eligible_users, 3)
require(len(eligible_users) >= 30 and all((len(g) >= 10 for g in activity_thirds)), 'fewer than 30 eligible target users')
target_rng = np.random.default_rng(SEED)
picked = [np.sort(target_rng.choice(g, size=10, replace=False)) for g in activity_thirds]
tpos = np.concatenate(picked)
targets = pd.DataFrame({'user_id': user_ids[tpos], 'activity_group': np.repeat(['Low', 'Medium', 'High'], 10), 'training_ratings': train_counts[tpos], 'test_ratings': test_counts[tpos]})
targets.to_csv(OUT / 'target_users.csv', index=False)
pd.DataFrame({'required': [total - n_test_total - n_val_total, n_val_total, n_test_total], 'actual': [(role_code == 0).sum(), (role_code == 1).sum(), (role_code == 2).sum()]}, index=['training', 'validation', 'test']).to_csv(OUT / 'split_summary.csv')
tidx = np.full(m_all, -1)
tidx[tpos] = np.arange(30)
train = role == 'training'
R = sp.csr_matrix((data['rating'].to_numpy()[train], (user_codes[train], item_codes[train])), shape=(m_all, n_all))
B = R.copy()
B.data[:] = 1.0
user_count = np.asarray(B.sum(axis=1)).ravel()
item_count = np.asarray(B.sum(axis=0)).ravel()
mu = np.asarray(R.sum(axis=1)).ravel() / user_count
item_mean = np.asarray(R.sum(axis=0)).ravel() / np.maximum(item_count, 1)
user_std = np.array([R.data[R.indptr[u]:R.indptr[u + 1]].std() for u in range(m_all)])
R2 = R.multiply(R).tocsr()
C = R.copy()
C.data = C.data - np.repeat(mu, np.diff(R.indptr))
C2 = C.multiply(C).tocsr()
RT, BT, R2T, CT, C2T = (M.T.tocsr() for M in (R, B, R2, C, C2))
titles = None
if (ROOT / 'dataset' / 'books.csv').exists():
    titles = pd.read_csv(ROOT / 'dataset' / 'books.csv', usecols=['book_id', 'title']).drop_duplicates('book_id').set_index('book_id')['title']

def title_of(book_id, width=45):
    if titles is None or book_id not in titles.index:
        return ''
    text = str(titles.loc[book_id])
    return text if len(text) <= width else text[:width - 3] + '...'

def build_requests(which):
    """All (target user, item) pairs of one held-out set, plus what we need to answer them quickly."""
    mask = (role == which) & (tidx[user_codes] >= 0)
    t = tidx[user_codes[mask]]
    users = tpos[t]
    return {'t': t, 'user': users, 'item': item_codes[mask], 'actual': data['rating'].to_numpy()[mask].astype(float), 'rated_items': [R.indices[R.indptr[u]:R.indptr[u + 1]] for u in users], 'rated_vals': [R.data[R.indptr[u]:R.indptr[u + 1]] for u in users]}
REQ = {'validation': build_requests('validation'), 'test': build_requests('test')}
n_test, n_val = (len(REQ['test']['item']), len(REQ['validation']['item']))
say('AIE425 - Section 2, Part 2: Item-based collaborative filtering')
say(f'Cleaned data: {len(raw):,} rows, {int(bad_rows.sum()):,} invalid and {len(valid) - total:,} duplicate user-book rows removed (last record kept). Split (seed {SEED}): {train.sum():,} training ratings, {m_all:,} users, {n_all:,} books; eligible requests |E|: {n_test} test pairs and {n_val} validation pairs of the 30 target users.')
say()
say('CONVENTIONS AND EQUATIONS (the same rules are used for every method so the comparisons are fair)')
say('- Missing ratings are never zeros. Every sum runs over observed training ratings only; validation/test ratings are never used to build similarities.')
say("- U_ij = users who rated both item i and item j (the 'common raters'). A candidate item needs |U_ij| >= 2; otherwise the pair is not eligible.")
say("- Adjusted cosine (user-mean-centered), centering uses the user's COMPLETE training history, sums over the common raters:")
say('    adj(i,j) = sum_{u in U_ij} (r_ui - mu_u)(r_uj - mu_u) / ( sqrt(sum_{u in U_ij} (r_ui - mu_u)^2) * sqrt(sum_{u in U_ij} (r_uj - mu_u)^2) )')
say("- Item raw cosine: sum_U r_ui r_uj / (sqrt(sum_U r_ui^2) sqrt(sum_U r_uj^2)); item Pearson: the same form centered on the two items' means over U_ij.")
say('- Undefined values (zero denominator, e.g. all common deviations are 0) stay NaN, are counted, and are never turned into 0; they cannot be neighbors.')
say('- Prediction: the k most similar items that user u has rated (only similarity > 0 counts, k is a maximum):')
say('    r_hat(u,i) = mu_u + sum_j s_ij (r_uj - mu_u) / sum_j |s_ij|   (adjusted cosine; with positive weights this equals sum_j s_ij r_uj / sum_j s_ij)')
say('    raw cosine: sum_j s_ij r_uj / sum_j |s_ij|;  Pearson: mean_i + sum_j s_ij (r_uj - mean_j,U_ij) / sum_j |s_ij|.  Predictions are not clipped.')
say("- Significance weighting on item pairs (lecture rule): s'_ij = s_ij * DS_ij, DS_ij = min(|U_ij|, beta) / beta, beta in {5, 10, 20, 40}.")
say('- MAE / RMSE only on successful predictions T, coverage = |P| / |E| * 100. Methods with different coverage are never ranked by MAE alone.')
say('- Tie-break for equal similarities: more common raters first, then the smaller book id.')
test_items = np.unique(REQ['test']['item'])
needed_items = np.unique(np.concatenate([REQ['test']['item'], REQ['validation']['item']]))
nq = len(needed_items)
q_row = np.full(n_all, -1)
q_row[needed_items] = np.arange(nq)
for which in REQ:
    REQ[which]['qrow'] = q_row[REQ[which]['item']]
by_popularity = test_items[np.argsort(item_count[test_items], kind='mergesort')]
thirds = np.array_split(by_popularity, 3)
pick_rng = np.random.default_rng(SEED)
rare_items = np.sort(pick_rng.choice(thirds[0], N_PER_GROUP, replace=False))
popular_items = np.sort(pick_rng.choice(thirds[2], N_PER_GROUP, replace=False))
target_items = np.concatenate([popular_items, rare_items])
item_group = np.array(['frequent'] * N_PER_GROUP + ['infrequent'] * N_PER_GROUP)
target_rows = q_row[target_items]
requests_per_item = pd.Series(REQ['test']['item']).value_counts()
target_table = pd.DataFrame({'book_id': item_ids[target_items], 'group': item_group, 'training_ratings': item_count[target_items].astype(int), 'training_mean': item_mean[target_items], 'test_requests': [int(requests_per_item.get(i, 0)) for i in target_items], 'title': [title_of(item_ids[i]) for i in target_items]})
SIM = {name: np.full((nq, n_all), np.nan) for name in MEAS}
CO = np.zeros((nq, n_all), dtype=np.int32)
SN = np.zeros((nq, n_all), dtype=np.float32)

def safe_divide(num, den, usable):
    """num/den where usable, NaN elsewhere - nothing is silently replaced by zero"""
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=usable)
    return out
clock = time.perf_counter()
for start in range(0, nq, CHUNK):
    rows = needed_items[start:start + CHUNK]
    part = slice(start, start + len(rows))
    Bq, Rq = (BT[rows], RT[rows])
    co = (Bq @ B).toarray()
    co[np.arange(len(rows)), rows] = 0
    eligible = co >= MIN_CO
    dot = (Rq @ R).toarray()
    sq_i, sq_j = ((R2T[rows] @ B).toarray(), (Bq @ R2).toarray())
    sum_i, sum_j = ((Rq @ B).toarray(), (Bq @ R).toarray())
    raw_den = np.sqrt(sq_i * sq_j)
    SIM['raw'][part] = safe_divide(dot, raw_den, eligible & (raw_den > 0))
    adj_num = (CT[rows] @ C).toarray()
    adj_den = np.sqrt((C2T[rows] @ B).toarray() * (Bq @ C2).toarray())
    SIM['adj'][part] = safe_divide(adj_num, adj_den, eligible & (adj_den > 1e-12))
    var_i, var_j = (co * sq_i - sum_i ** 2, co * sq_j - sum_j ** 2)
    pcc_den = np.sqrt(np.maximum(var_i, 0) * np.maximum(var_j, 0))
    SIM['pcc'][part] = safe_divide(co * dot - sum_i * sum_j, pcc_den, eligible & (var_i > 0) & (var_j > 0))
    CO[part], SN[part] = (co, sum_j)
SIM_SECONDS = time.perf_counter() - clock
eligible_all = CO >= MIN_CO
say()
say(f'Similarities computed for {nq:,} items against all {n_all - 1:,} other items in {SIM_SECONDS:.1f} s ({eligible_all.sum():,} eligible item pairs with >= {MIN_CO} common raters). Undefined values among the eligible pairs: ' + ', '.join((f'{LABEL[n]} {int((eligible_all & np.isnan(SIM[n])).sum()):,}' for n in MEAS)) + '.')

def top_k(sim, co, ids, k):
    """positions of the k largest positive similarities (NaN never qualifies); ties: more common raters, then smaller id"""
    with np.errstate(invalid='ignore'):
        pos = np.nonzero(sim > 0)[0]
    if len(pos) > k:
        cutoff = np.partition(sim[pos], -k)[-k]
        pos = pos[sim[pos] >= cutoff]
    return pos[np.lexsort((ids[pos], -co[pos], -sim[pos]))][:k]

def discounted(name, beta):
    """similarity matrix after significance weighting (beta=None -> unchanged)"""
    return SIM[name] if beta is None else SIM[name] * np.minimum(CO / beta, 1.0)

def predict(name, S, which, k, beta=None, hard_min=None):
    """Item-based predictions for one request set. hard_min drops neighbors with fewer common raters than the threshold."""
    req = REQ[which]
    size = len(req['item'])
    out = {key: np.full(size, np.nan) for key in ('pred', 'mean_co', 'mean_sim', 'mean_ds')}
    out['used'] = np.zeros(size, dtype=int)
    for n in range(size):
        row, cand = (req['qrow'][n], req['rated_items'][n])
        s, c = (S[row, cand], CO[row, cand])
        if hard_min is not None:
            s = np.where(c >= hard_min, s, np.nan)
        chosen = top_k(s, c, cand, k)
        if len(chosen) == 0:
            continue
        w, rated = (s[chosen], req['rated_vals'][n][chosen])
        if name == 'adj':
            base = offset = mu[req['user'][n]]
        elif name == 'pcc':
            base, offset = (item_mean[req['item'][n]], SN[row, cand[chosen]] / c[chosen])
        else:
            base = offset = 0.0
        out['pred'][n] = base + (w * (rated - offset)).sum() / w.sum()
        out['used'][n], out['mean_co'][n], out['mean_sim'][n] = (len(chosen), c[chosen].mean(), w.mean())
        out['mean_ds'][n] = 1.0 if beta is None else np.minimum(c[chosen] / beta, 1.0).mean()
    return out

def metrics(actual, pred, mask=None):
    mask = ~np.isnan(pred) if mask is None else mask
    err = actual[mask] - pred[mask]
    return {'eligible': len(pred), 'predicted': int(mask.sum()), 'coverage_%': mask.mean() * 100, 'MAE': np.abs(err).mean() if mask.any() else np.nan, 'RMSE': np.sqrt((err ** 2).mean()) if mask.any() else np.nan}

def paired_bootstrap(diff, reps=2000):
    """95% interval of the mean of paired differences (seeded)"""
    rng = np.random.default_rng(SEED)
    means = diff[rng.integers(0, len(diff), size=(reps, len(diff)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])
RES = {}
for name in MEAS:
    for beta in [None] + BETAS:
        S = discounted(name, beta)
        for k in KS:
            for which in ('validation', 'test'):
                started = time.perf_counter()
                result = predict(name, S, which, k, beta)
                result['seconds'] = time.perf_counter() - started
                RES[name, beta, k, which] = result
actual = {which: REQ[which]['actual'] for which in REQ}
LISTS = {}
for name in MEAS:
    for beta in [None] + BETAS:
        S = discounted(name, beta)
        LISTS[name, beta] = [top_k(S[r], CO[r], np.arange(n_all), 10) for r in target_rows]
UM = ['raw', 'mcs', 'pcc']
U_LABEL = {'raw': 'raw cosine', 'mcs': 'mean-centered cosine', 'pcc': 'Pearson'}
say()
say("USER-BASED BASELINE (same conventions as above, user-user: raw cosine, mean-centered cosine with the user's complete training mean, Pearson on the co-rated books; prediction r_hat(u,i) = mu_u + sum_v s_uv (r_vi - mu_v) / sum_v |s_uv| over the k most similar users who rated item i, only s > 0 counts).")
Rc = R.tocsc()
clock = time.perf_counter()
Rt, Bt = (R[tpos], B[tpos])
CO_U = (Bt @ B.T).toarray()
CO_U[np.arange(30), tpos] = 0
u_dot, u_nt, u_nn = ((Rt @ R.T).toarray(), (R2[tpos] @ B.T).toarray(), (Bt @ R2.T).toarray())
u_st, u_sn = ((Rt @ B.T).toarray(), (Bt @ R.T).toarray())
u_ok = CO_U >= MIN_CO
u_raw_den = np.sqrt(u_nt * u_nn)
u_mcs_den = np.sqrt((C2[tpos] @ B.T).toarray() * (Bt @ C2.T).toarray())
u_var_t, u_var_n = (CO_U * u_nt - u_st ** 2, CO_U * u_nn - u_sn ** 2)
SIM_U = {'raw': safe_divide(u_dot, u_raw_den, u_ok & (u_raw_den > 0)), 'mcs': safe_divide((C[tpos] @ C.T).toarray(), u_mcs_den, u_ok & (u_mcs_den > 1e-12)), 'pcc': safe_divide(CO_U * u_dot - u_st * u_sn, np.sqrt(np.maximum(u_var_t, 0) * np.maximum(u_var_n, 0)), u_ok & (u_var_t > 0) & (u_var_n > 0))}
USER_SECONDS = time.perf_counter() - clock
del u_dot, u_nt, u_nn, u_st, u_raw_den, u_mcs_den, u_var_t, u_var_n

def user_predict(name, S, which, k):
    req = REQ[which]
    size = len(req['item'])
    pred, used = (np.full(size, np.nan), np.zeros(size, dtype=int))
    for n in range(size):
        t, i = (req['t'][n], req['item'][n])
        raters, ratings_of_raters = (Rc.indices[Rc.indptr[i]:Rc.indptr[i + 1]], Rc.data[Rc.indptr[i]:Rc.indptr[i + 1]])
        s, c = (S[t, raters], CO_U[t, raters])
        chosen = top_k(s, c, raters, k)
        if len(chosen) == 0:
            continue
        w, r_v, v = (s[chosen], ratings_of_raters[chosen], raters[chosen])
        if name == 'raw':
            base, offset = (0.0, 0.0)
        elif name == 'mcs':
            base, offset = (mu[tpos[t]], mu[v])
        else:
            base, offset = (mu[tpos[t]], u_sn[t, v] / c[chosen])
        pred[n] = base + (w * (r_v - offset)).sum() / w.sum()
        used[n] = len(chosen)
    return (pred, used)
UPRED, user_rows, wide_test, wide_val = ({}, [], {}, {})
for name in UM:
    for beta in [None] + BETAS:
        S = SIM_U[name] if beta is None else SIM_U[name] * np.minimum(CO_U / beta, 1.0)
        for k in KS:
            started = time.perf_counter()
            p_val, _ = user_predict(name, S, 'validation', k)
            p_test, used_test = user_predict(name, S, 'test', k)
            seconds = time.perf_counter() - started
            UPRED[name, beta, k] = (p_val, p_test, used_test)
            tag = f'{name}_{beta_name(beta)}_{k}'
            wide_test[f'pred_{tag}'], wide_test[f'used_{tag}'], wide_val[f'pred_{tag}'] = (p_test, used_test, p_val)
            row = {'similarity': U_LABEL[name], 'similarity_key': name, 'beta': beta_name(beta), 'k': k, 'predict_seconds': seconds}
            row.update({f'val_{a}': b for a, b in metrics(REQ['validation']['actual'], p_val).items() if a != 'eligible'})
            row.update({f'test_{a}': b for a, b in metrics(REQ['test']['actual'], p_test).items()})
            user_rows.append(row)
user_grid = pd.DataFrame(user_rows)
user_wide = pd.DataFrame({'target_user': targets['user_id'].to_numpy()[REQ['test']['t']], 'book_id': item_ids[REQ['test']['item']], 'actual': REQ['test']['actual'], **wide_test})
user_wide_val = pd.DataFrame({'target_user': targets['user_id'].to_numpy()[REQ['validation']['t']], 'book_id': item_ids[REQ['validation']['item']], 'actual': REQ['validation']['actual'], **wide_val})
user_cost = {'similarity_seconds_for_30_targets': USER_SECONDS, 'similarity_values_computed': int(30 * (m_all - 1))}
user_overlap = CO_U[u_ok]
repl_user_rows = []
for name in UM:
    base_lists = [top_k(SIM_U[name][t], CO_U[t], np.arange(m_all), 10) for t in range(30)]
    for beta in BETAS:
        S = SIM_U[name] * np.minimum(CO_U / beta, 1.0)
        for t in range(30):
            new_list = top_k(S[t], CO_U[t], np.arange(m_all), 10)
            repl_user_rows.append({'similarity': U_LABEL[name], 'beta': beta, 'target_user': targets['user_id'][t], 'replaced_%': len(set(base_lists[t]) - set(new_list)) / len(base_lists[t]) * 100 if len(base_lists[t]) else np.nan})
user_repl = pd.DataFrame(repl_user_rows)
u_config = {}
for name in UM:
    same = np.all([~np.isnan(UPRED[name, b, K][0]) for b in BETAS], axis=0)
    val_mae = {b: metrics(REQ['validation']['actual'], UPRED[name, b, K][0], same)['MAE'] for b in BETAS}
    best_b = min(BETAS, key=lambda b: (round(val_mae[b], 12), b))
    base_same = same & ~np.isnan(UPRED[name, None, K][0])
    m0 = metrics(REQ['validation']['actual'], UPRED[name, None, K][0], base_same)['MAE']
    m1 = metrics(REQ['validation']['actual'], UPRED[name, best_b, K][0], base_same)['MAE']
    u_config[name] = None if m0 <= m1 else best_b
mean_val_by_k = {k: np.mean([metrics(REQ['validation']['actual'], UPRED[n, u_config[n], k][0])['MAE'] for n in UM]) for k in KS}
u_k = min(KS, key=lambda k: (round(mean_val_by_k[k], 12), k))
u_name = min(UM, key=lambda n: metrics(REQ['validation']['actual'], UPRED[n, u_config[n], u_k][0])['MAE'])
best_user = {'similarity_key': u_name, 'similarity': U_LABEL[u_name], 'beta': beta_name(u_config[u_name]), 'k': u_k}
say(f"User-based baseline computed in {USER_SECONDS:.1f} s for the similarity stage. Best user-based method (validation data): {best_user['similarity']}, beta = {best_user['beta']}, k = {u_k}.")
say()
say('=' * 100)
say('CASE STUDY 1 - ADJUSTED COSINE AND ITEM RELATIONSHIPS')
say('=' * 100)
say()
say('Tasks 1-2: adjusted cosine implemented with user-mean-centered ratings; the 20 target items (seed 425) are drawn from the items requested in the test set so that every one has predictions to check:')
say(f'10 frequently rated items come from the most-rated third ({item_count[thirds[2]].min():.0f}-{item_count[thirds[2]].max():.0f} training ratings), 10 infrequently rated items from the least-rated third ({item_count[thirds[0]].min():.0f}-{item_count[thirds[0]].max():.0f} training ratings).')
show(target_table, 'case1_target_items.csv')
rows3 = []
for idx, row in enumerate(target_rows):
    ok = eligible_all[row]
    sim = SIM['adj'][row]
    with np.errstate(invalid='ignore'):
        rows3.append({'book_id': item_ids[target_items[idx]], 'group': item_group[idx], 'training_ratings': int(item_count[target_items[idx]]), 'eligible_candidates': int(ok.sum()), 'median_common_raters': float(np.median(CO[row][ok])) if ok.any() else np.nan, 'max_common_raters': int(CO[row].max()), 'positive_sim': int((ok & (sim > 0)).sum()), 'negative_sim': int((ok & (sim < 0)).sum()), 'undefined_sim': int((ok & np.isnan(sim)).sum()), 'max_adjusted_cosine': np.nanmax(np.where(ok, sim, np.nan))})
candidate_summary = pd.DataFrame(rows3)
say()
say('Task 3: similarity of each target item to every eligible candidate item (candidate = another item with at least 2 common raters):')
show(candidate_summary, 'case1_candidate_summary.csv')
long_rows = []
for idx, row in enumerate(target_rows):
    cand = np.nonzero(eligible_all[row])[0]
    long_rows.append(pd.DataFrame({'target_book': item_ids[target_items[idx]], 'group': item_group[idx], 'candidate_book': item_ids[cand], 'common_raters': CO[row, cand], 'adjusted_cosine': SIM['adj'][row, cand]}))
pd.concat(long_rows).to_csv(OUT / 'case1_target_item_similarities.csv', index=False)
say(f'All {sum((len(x) for x in long_rows)):,} (target item, candidate item) similarities are saved in case1_target_item_similarities.csv.')
top_rows = []
for idx, row in enumerate(target_rows):
    for rank, j in enumerate(LISTS['adj', None][idx], start=1):
        top_rows.append({'target_book': item_ids[target_items[idx]], 'group': item_group[idx], 'rank': rank, 'similar_book': item_ids[j], 'adjusted_cosine': SIM['adj'][row, j], 'common_raters': int(CO[row, j]), 'similar_item_training_ratings': int(item_count[j]), 'similar_item_mean': item_mean[j], 'title': title_of(item_ids[j])})
top_table = pd.DataFrame(top_rows)
say()
say('Task 4: top-10 similar items per target item (first two frequent and first two infrequent items shown, all 20 in case1_top10_similar_items.csv):')
shown_books = list(item_ids[popular_items[:2]]) + list(item_ids[rare_items[:2]])
show(top_table[top_table['target_book'].isin(shown_books)], None, max_rows=40)
top_table.to_csv(OUT / 'case1_top10_similar_items.csv', index=False)
lists_summary = top_table.groupby('group').agg(lists=('target_book', 'nunique'), mean_top1=('adjusted_cosine', lambda s: s[top_table.loc[s.index, 'rank'] == 1].mean()), mean_common_raters=('common_raters', 'mean'), min_common_raters=('common_raters', 'min'), share_below_10=('common_raters', lambda s: (s < 10).mean() * 100))
lists_summary['avg_list_length'] = top_table.groupby('group').size() / lists_summary['lists']
say('Reliability of the top-10 lists (share_below_10 = % of list entries that rest on fewer than 10 common raters):')
show(lists_summary.reset_index(), 'case1_top10_reliability.csv')
f, r_ = (lists_summary.loc['frequent'], lists_summary.loc['infrequent'])
say(f"Interpretation: without discounting, the top-10 lists of frequently rated items rest on {f['mean_common_raters']:.1f} common raters per neighbor on average and those of infrequently rated items on {r_['mean_common_raters']:.1f}; {f['share_below_10']:.0f}% and {r_['share_below_10']:.0f}% of the entries have fewer than 10 common raters, and the mean top-1 similarity is {f['mean_top1']:.2f} / {r_['mean_top1']:.2f}. " + ('So in BOTH groups the undiscounted ranking is led by pairs with a perfect similarity that comes from a handful of common raters, not by the best-supported neighbors - popular items are not protected against this because they have so many candidates that some candidate always matches perfectly by chance.' if f['share_below_10'] > 90 and r_['share_below_10'] > 90 else 'The two groups differ in how well their neighbors are supported (see the table).'))
plt.figure(figsize=(9, 5.5))
for label, color in (('frequent', 'tab:blue'), ('infrequent', 'tab:red')):
    rows_g = target_rows[item_group == label]
    ok = eligible_all[rows_g] & (SIM['adj'][rows_g] > 0)
    plt.scatter(CO[rows_g][ok], SIM['adj'][rows_g][ok], s=3, alpha=0.25, color=color, label=f'{label} target items', rasterized=True)
plt.xscale('log')
plt.xlabel('Number of common raters (log scale)')
plt.ylabel('Adjusted cosine similarity')
plt.title('Item-based: adjusted cosine vs. common raters (20 target items, positive similarities)')
plt.legend(markerscale=4)
plt.tight_layout()
plt.savefig(FIG / 'case1_adjusted_cosine_vs_common_raters.png', dpi=150)
plt.close()
pos_pairs = eligible_all[target_rows] & (SIM['adj'][target_rows] > 0)
pair_sim, pair_co = (SIM['adj'][target_rows][pos_pairs], CO[target_rows][pos_pairs])
few, many = (pair_co <= 5, pair_co >= 20)
say(f'Figure saved: figures/case1_adjusted_cosine_vs_common_raters.png. Interpretation: {few.sum():,} of {pos_pairs.sum():,} positive pairs ({few.mean() * 100:.1f}%) have 5 or fewer common raters; {(pair_sim[few] >= 0.9).mean() * 100:.1f}% of them have adjusted cosine >= 0.9, against {(pair_sim[many] >= 0.9).mean() * 100:.2f}% of the {many.sum():,} pairs with 20 or more common raters (maximum {pair_sim[many].max():.2f}). Extreme values come almost only from tiny overlaps, so a high adjusted cosine on its own is weak evidence.')
say()
say('Task 5: predictions for the eligible test pairs (item-based adjusted cosine, k = 10, no discounting):')
base_item = RES['adj', None, K, 'test']
m_item = metrics(actual['test'], base_item['pred'])
say(f"|E| = {m_item['eligible']}, |P| = {m_item['predicted']}, coverage {m_item['coverage_%']:.2f}%, MAE {m_item['MAE']:.2f}, RMSE {m_item['RMSE']:.2f}; mean number of neighbors used {base_item['used'][base_item['used'] > 0].mean():.1f}.")
is_target_item = np.isin(REQ['test']['item'], target_items)
group_of_item = dict(zip(target_items, item_group))
subset = pd.DataFrame({'group': [group_of_item[i] for i in REQ['test']['item'][is_target_item]], 'actual': actual['test'][is_target_item], 'pred': base_item['pred'][is_target_item]})
subset_rows = []
for label, part in subset.groupby('group'):
    done = part.dropna()
    subset_rows.append({'group': label, 'test_requests': len(part), 'predicted': len(done), 'MAE': (done['actual'] - done['pred']).abs().mean(), 'RMSE': np.sqrt(((done['actual'] - done['pred']) ** 2).mean())})
say('Same predictions restricted to the test requests of the 20 target items:')
show(pd.DataFrame(subset_rows), 'case1_target_item_predictions.csv')
ub_beta = 'none' if best_user['beta'] == 'none' else int(best_user['beta'])
ub_tag = f"{best_user['similarity_key']}_{ub_beta}_{int(best_user['k'])}"
user_pred, user_used = (user_wide[f'pred_{ub_tag}'].to_numpy(), user_wide[f'used_{ub_tag}'].to_numpy())
same_tag = f'mcs_none_{K}'
say()
say(f"Task 6: item-based vs the best user-based method ({best_user['similarity']}, beta = {ub_beta}, k = {best_user['k']}; chosen on validation data) on the same {n_test} test requests.")
both = ~np.isnan(base_item['pred']) & ~np.isnan(user_pred)
rows6 = []
for label, pred in [('item-based adjusted cosine (no discount, k=10)', base_item['pred']), (f"user-based {best_user['similarity']} (beta={ub_beta}, k={best_user['k']})", user_pred), ('user-based mean-centered cosine (no discount, k=10)', user_wide[f'pred_{same_tag}'].to_numpy())]:
    own, common = (metrics(actual['test'], pred), metrics(actual['test'], pred, both))
    rows6.append({'method': label, 'predicted': own['predicted'], 'coverage_%': own['coverage_%'], 'MAE': own['MAE'], 'RMSE': own['RMSE'], 'MAE_common_pairs': common['MAE'], 'RMSE_common_pairs': common['RMSE']})
comparison6 = pd.DataFrame(rows6)
say(f"MAE/RMSE use each method's own predictions; *_common_pairs use the {int(both.sum())} requests predicted by both main methods.")
show(comparison6, 'case1_item_vs_user_performance.csv')
diff = np.where(both, base_item['pred'] - user_pred, np.nan)
big = both & (np.abs(diff) >= BIG_DIFF)
say()
say(f'Task 7: requests where the two methods differ by at least {BIG_DIFF:.1f} rating point: {int(big.sum())} of {int(both.sum())} common requests ({big.sum() / both.sum() * 100:.1f}%); mean absolute difference over all common requests {np.nanmean(np.abs(diff)):.2f}.')
item_err, user_err = (np.abs(actual['test'] - base_item['pred']), np.abs(actual['test'] - user_pred))
detail = pd.DataFrame({'target_user': user_wide['target_user'], 'book_id': user_wide['book_id'], 'group': targets['activity_group'].to_numpy()[REQ['test']['t']], 'actual': actual['test'], 'item_pred': base_item['pred'], 'user_pred': user_pred, 'difference': diff, 'abs_difference': np.abs(diff), 'item_abs_error': item_err, 'user_abs_error': user_err, 'closer_method': np.where(item_err < user_err, 'item-based', np.where(item_err > user_err, 'user-based', 'tie')), 'user_mean': mu[REQ['test']['user']], 'user_rating_std': user_std[REQ['test']['user']], 'user_training_ratings': user_count[REQ['test']['user']].astype(int), 'item_training_ratings': item_count[REQ['test']['item']].astype(int), 'item_training_mean': item_mean[REQ['test']['item']], 'item_neighbors_used': base_item['used'], 'item_mean_common_raters': base_item['mean_co'], 'item_mean_similarity': base_item['mean_sim'], 'user_neighbors_used': user_used})
detail[both].to_csv(OUT / 'case1_all_common_requests.csv', index=False)
cases7 = detail[big].sort_values('abs_difference', ascending=False)
cases7.to_csv(OUT / 'case1_substantial_differences.csv', index=False)
say('Largest disagreements (full list in case1_substantial_differences.csv):')
show(cases7[['target_user', 'book_id', 'actual', 'item_pred', 'user_pred', 'difference', 'item_neighbors_used', 'user_neighbors_used', 'closer_method']], None, max_rows=12)
if len(cases7):
    winners = cases7['closer_method'].value_counts()
    say(f"In these {len(cases7)} cases the item-based prediction is closer to the true rating {int(winners.get('item-based', 0))} times, the user-based one {int(winners.get('user-based', 0))} times.")
say()
say("Task 8: what explains the differences? Each request is described by (a) the user's rating behavior, (b) the overlap behind the item neighborhood and (c) the neighborhood composition; we correlate each with the absolute difference between the two predictions (Spearman, common requests).")
common_detail = detail[both].copy()
common_detail['gap_user_mean_vs_item_mean'] = (common_detail['user_mean'] - common_detail['item_training_mean']).abs()
features = [('user rating behavior', 'user_rating_std', 'rating standard deviation of the user'), ('user rating behavior', 'gap_user_mean_vs_item_mean', '|user mean - item mean|'), ('user rating behavior', 'user_training_ratings', 'number of training ratings of the user'), ('item overlap', 'item_training_ratings', 'popularity of the requested item'), ('item overlap', 'item_mean_common_raters', 'mean common raters behind the item neighbors'), ('neighborhood composition', 'item_neighbors_used', 'number of item neighbors used'), ('neighborhood composition', 'user_neighbors_used', 'number of user neighbors used'), ('neighborhood composition', 'item_mean_similarity', 'mean similarity of the item neighbors')]
attribution = pd.DataFrame([{'explanation': group, 'feature': desc, 'spearman_with_abs_difference': common_detail[col].corr(common_detail['abs_difference'], method='spearman')} for group, col, desc in features])
attribution['abs_rho'] = attribution['spearman_with_abs_difference'].abs()
show(attribution.drop(columns='abs_rho'), 'case1_difference_attribution.csv', digits=3)
strongest = attribution.sort_values('abs_rho', ascending=False).iloc[0]
by_group = attribution.groupby('explanation')['abs_rho'].max().sort_values(ascending=False)
say(f"Interpretation: the strongest association is '{strongest['feature']}' (rho = {strongest['spearman_with_abs_difference']:.2f}, {strongest['explanation']}). Largest |rho| per explanation - " + ', '.join((f'{k}: {v:.2f}' for k, v in by_group.items())) + '. Correlation shows association, not proof of cause, so the grouped means below are the evidence to read it with.')
common_detail['item_popularity_group'] = pd.qcut(common_detail['item_training_ratings'], 3, labels=['low', 'medium', 'high'])
common_detail['item_neighbors_group'] = pd.cut(common_detail['item_neighbors_used'], [0, 4, 9, 10], labels=['1-4', '5-9', '10'])
group_tables = []
for col in ('group', 'item_popularity_group', 'item_neighbors_group'):
    table = common_detail.groupby(col, observed=True).agg(requests=('abs_difference', 'size'), mean_abs_difference=('abs_difference', 'mean'), item_MAE=('item_abs_error', 'mean'), user_MAE=('user_abs_error', 'mean')).reset_index()
    table.insert(0, 'grouped_by', {'group': 'user activity group', 'item_popularity_group': 'item popularity', 'item_neighbors_group': 'item neighbors used'}[col])
    group_tables.append(table.rename(columns={col: 'level'}))
group_tables = pd.concat(group_tables)
show(group_tables, 'case1_difference_by_group.csv')
if len(cases7):
    top_case = cases7.iloc[0]
    n = int(np.where((user_wide['target_user'].to_numpy() == top_case['target_user']) & (user_wide['book_id'].to_numpy() == top_case['book_id']))[0][0])
    row, cand = (REQ['test']['qrow'][n], REQ['test']['rated_items'][n])
    chosen = top_k(SIM['adj'][row, cand], CO[row, cand], cand, K)
    say()
    say(f"Worked example: user {top_case['target_user']} (mean {top_case['user_mean']:.2f}, rating std {top_case['user_rating_std']:.2f}) and book {top_case['book_id']} (training mean {top_case['item_training_mean']:.2f}, {int(top_case['item_training_ratings'])} training ratings); true rating {top_case['actual']:.0f}.")
    say(f"Item-based neighbors = the books this user rated that are most similar to the requested book: prediction {top_case['item_pred']:.2f}; user-based prediction {top_case['user_pred']:.2f} from {int(top_case['user_neighbors_used'])} neighbors.")
    example = pd.DataFrame({'neighbor_book': item_ids[cand[chosen]], 'adjusted_cosine': SIM['adj'][row, cand[chosen]], 'common_raters': CO[row, cand[chosen]], 'user_rating': REQ['test']['rated_vals'][n][chosen], 'centered_rating': REQ['test']['rated_vals'][n][chosen] - mu[REQ['test']['user'][n]]})
    show(example, 'case1_worked_example.csv')
plt.figure(figsize=(6.5, 6))
plt.scatter(user_pred[both & ~big], base_item['pred'][both & ~big], s=10, alpha=0.5, label='difference < 1 point')
plt.scatter(user_pred[big], base_item['pred'][big], s=16, alpha=0.8, color='tab:red', label='difference >= 1 point')
plt.plot([1, 5.5], [1, 5.5], color='gray', linewidth=1)
plt.xlabel(f"User-based prediction ({best_user['similarity']}, beta={ub_beta}, k={best_user['k']})")
plt.ylabel('Item-based prediction (adjusted cosine, k=10)')
plt.title('Item-based vs user-based predictions for the same test requests')
plt.legend()
plt.tight_layout()
plt.savefig(FIG / 'case1_item_vs_user_predictions.png', dpi=150)
plt.close()
say('Figure saved: figures/case1_item_vs_user_predictions.png (points on the diagonal agree; red points differ by at least one rating point).')
say()
say('Q2.9 - Why is user-mean centering appropriate when calculating adjusted cosine similarity between items?')
say("Because the two items are compared through the SAME users, and users use the scale differently: a generous user gives 4-5 to almost everything, a strict one 2-3. Raw ratings therefore mix the item's quality with the user's habit, and the habit is shared by both items, so it makes unrelated items look similar. Subtracting the user's own mean turns a rating into 'liked more / less than this user usually does', which is the part of the signal that says something about the item.")
tr = target_rows
elig = eligible_all[tr] & ~np.isnan(SIM['adj'][tr])
raw_vals, adj_vals = (SIM['raw'][tr][elig], SIM['adj'][tr][elig])
rho_ra = pd.Series(raw_vals).corr(pd.Series(adj_vals), method='spearman')
inflated = ((raw_vals >= 0.9) & (adj_vals <= 0)).sum()
say(f'In the data (eligible pairs of the 20 target items): raw cosine of positive ratings is always positive (min {np.nanmin(raw_vals):.2f}, median {np.median(raw_vals):.2f}) while the adjusted cosine ranges from {adj_vals.min():.2f} to {adj_vals.max():.2f} (median {np.median(adj_vals):.2f}); {inflated:,} pairs ({inflated / len(raw_vals) * 100:.1f}%) have raw cosine >= 0.9 but adjusted cosine <= 0; Spearman correlation between the two measures {rho_ra:.2f}.')
say(f"Effect on accuracy (test, k = 10, no discount): item raw cosine MAE {metrics(actual['test'], RES['raw', None, K, 'test']['pred'])['MAE']:.2f} vs adjusted cosine {metrics(actual['test'], RES['adj', None, K, 'test']['pred'])['MAE']:.2f}.")
say()
say('Q2.10 - Can two items have strongly positive adjusted cosine similarity even when their average ratings are substantially different?')
say("Yes. Adjusted cosine looks at how the common raters' DEVIATIONS from their own means line up, not at the level of the item's average. If every common rater likes item X a bit more than usual and item Y a lot more than usual (or Y a bit less than usual), the deviation vectors point the same way although the averages differ.")
example_means = np.array([3.5, 3.5, 3.5, 3.5])
x_ratings, y_ratings = (np.array([5, 5, 4, 5.0]), np.array([4, 4, 4, 4.0]))
dx, dy = (x_ratings - example_means, y_ratings - example_means)
say(f'Constructed example: four raters whose own mean is 3.5 give item X the ratings {x_ratings.astype(int).tolist()} (average {x_ratings.mean():.2f}) and item Y {y_ratings.astype(int).tolist()} (average {y_ratings.mean():.2f}); deviations {dx.tolist()} and {dy.tolist()}; adjusted cosine = {dx @ dy:.2f} / ({np.sqrt(dx @ dx):.2f} * {np.sqrt(dy @ dy):.2f}) = {dx @ dy / np.sqrt(dx @ dx * (dy @ dy)):.2f}.')
found = pd.DataFrame()
for min_co, min_sim, min_gap in [(30, 0.5, 0.75), (20, 0.4, 0.6), (10, 0.3, 0.5)]:
    gap = np.abs(item_mean[target_items][:, None] - item_mean[None, :])
    hit = eligible_all[tr] & (SIM['adj'][tr] >= min_sim) & (CO[tr] >= min_co) & (gap >= min_gap)
    if hit.any():
        a_idx, b_idx = np.nonzero(hit)
        found = pd.DataFrame({'book_a': item_ids[target_items[a_idx]], 'book_b': item_ids[b_idx], 'mean_a': item_mean[target_items[a_idx]], 'mean_b': item_mean[b_idx], 'mean_gap': gap[a_idx, b_idx], 'common_raters': CO[tr][a_idx, b_idx], 'adjusted_cosine': SIM['adj'][tr][a_idx, b_idx]}).sort_values('mean_gap', ascending=False)
        say(f'Real pairs in the data (>= {min_co} common raters, adjusted cosine >= {min_sim}, training means differing by >= {min_gap}): {len(found)} among the 20 target items; the largest gaps:')
        show(found.head(5), 'q210_real_pairs.csv')
        break
if found.empty:
    say('No real pair meets even the relaxed thresholds, so only the constructed example is available.')
say()
say('=' * 100)
say('CASE STUDY 2 - ITEM-BASED SIGNIFICANCE WEIGHTING')
say('=' * 100)
say()
say('Task 1: number of common raters for every item pair of the 20 target items (all pairs with at least one common rater are saved in case2_common_raters_target_items.csv).')
co_rows = []
for idx, row in enumerate(target_rows):
    cand = np.nonzero(CO[row] > 0)[0]
    co_rows.append(pd.DataFrame({'target_book': item_ids[target_items[idx]], 'group': item_group[idx], 'candidate_book': item_ids[cand], 'common_raters': CO[row, cand]}))
pd.concat(co_rows).to_csv(OUT / 'case2_common_raters_target_items.csv', index=False)
co_summary = []
for label in ('frequent', 'infrequent'):
    values = CO[target_rows[item_group == label]]
    ok = values >= MIN_CO
    entry = {'group': label, 'pairs_with_common_raters': int((values > 0).sum()), 'eligible_pairs': int(ok.sum()), 'median_common_raters': float(np.median(values[ok])), 'max_common_raters': int(values.max())}
    entry.update({f'share_>=_{b}_%': (values[ok] >= b).mean() * 100 for b in BETAS})
    co_summary.append(entry)
co_summary = pd.DataFrame(co_summary)
show(co_summary, 'case2_common_raters_summary.csv')
say('Task 2: beta in {5, 10, 20, 40} is meaningful because the share of eligible pairs that reach the threshold is neither ~0% nor ~100% (columns share_>=_beta above and, over all requested items, ' + ', '.join((f'beta={b}: {(CO[eligible_all] >= b).mean() * 100:.1f}%' for b in BETAS)) + f"; maximum overlap {int(CO.max()):,}). For the infrequent target items only {co_summary.loc[1, 'share_>=_40_%']:.1f}% of the eligible pairs reach 40, so beta = 40 is already close to a hard filter for them. All four values are tested for adjusted cosine, raw cosine and Pearson.")
repl_rows = []
for name in MEAS:
    for beta in BETAS:
        for idx in range(len(target_rows)):
            old, new = (list(LISTS[name, None][idx]), list(LISTS[name, beta][idx]))
            repl_rows.append({'similarity': LABEL[name], 'beta': beta, 'book_id': item_ids[target_items[idx]], 'group': item_group[idx], 'list_before': len(old), 'replaced_%': len(set(old) - set(new)) / len(old) * 100 if old else np.nan, 'mean_common_raters_before': CO[target_rows[idx], old].mean() if old else np.nan, 'mean_common_raters_after': CO[target_rows[idx], new].mean() if new else np.nan, 'retained_but_reordered': sum((old.index(x) != new.index(x) for x in set(old) & set(new)))})
repl = pd.DataFrame(repl_rows)
repl.to_csv(OUT / 'case2_top10_replacement_per_item.csv', index=False)
repl_summary = repl.groupby(['similarity', 'beta']).agg(mean_replaced_pct=('replaced_%', 'mean'), min_replaced=('replaced_%', 'min'), max_replaced=('replaced_%', 'max'), reordered_entries=('retained_but_reordered', 'sum'), common_raters_before=('mean_common_raters_before', 'mean'), common_raters_after=('mean_common_raters_after', 'mean')).reset_index()
say()
say('Task 3: top-10 similar-item lists before vs after discounting (percentage of neighbors replaced, mean over the 20 target items; per item in case2_top10_replacement_per_item.csv):')
show(repl_summary, 'case2_top10_replacement_summary.csv')
adj_groups = repl[repl['similarity'] == LABEL['adj']].groupby(['group', 'beta'])['replaced_%'].mean().unstack()
say('Adjusted cosine, replaced neighbors (%) by item group and beta:')
say(adj_groups.round(2).to_string())
adj_sum = repl_summary[repl_summary['similarity'] == LABEL['adj']].set_index('beta')
say(f"Interpretation: significance weighting changes the top-10 lists a lot - with beta = {BETAS[0]} {adj_sum.loc[BETAS[0], 'mean_replaced_pct']:.0f}% of the neighbors are replaced and with beta = {BETAS[-1]} {adj_sum.loc[BETAS[-1], 'mean_replaced_pct']:.0f}%. The replacements are the neighbors that were ranked high only because of a tiny overlap: the average number of common raters behind a top-10 neighbor rises from {adj_sum.loc[BETAS[0], 'common_raters_before']:.1f} to {adj_sum.loc[BETAS[0], 'common_raters_after']:.1f} (beta = {BETAS[0]}) and {adj_sum.loc[BETAS[-1], 'common_raters_after']:.1f} (beta = {BETAS[-1]}). The lists are therefore very unstable under discounting, but the unstable part is the unreliable part.")
first_frequent, first_rare = (0, N_PER_GROUP)
for idx in (first_frequent, first_rare):
    before_ids, after_ids = (LISTS['adj', None][idx], LISTS['adj', 10][idx])
    say(f'Example, book {item_ids[target_items[idx]]} ({item_group[idx]}), adjusted cosine: top-10 before {item_ids[before_ids].tolist()} -> after beta = 10 {item_ids[after_ids].tolist()}; common raters behind the neighbors {CO[target_rows[idx], before_ids].tolist()} -> {CO[target_rows[idx], after_ids].tolist()}.')
say()
say('Task 4: prediction accuracy and coverage before and after discounting (k = 10).')
grid_rows = []
for name in MEAS:
    for beta in [None] + BETAS:
        for k in KS:
            rv, rt = (RES[name, beta, k, 'validation'], RES[name, beta, k, 'test'])
            row = {'family': 'item-based', 'similarity': LABEL[name], 'similarity_key': name, 'beta': beta_name(beta), 'k': k, 'predict_seconds': rv['seconds'] + rt['seconds']}
            row.update({f'val_{a}': b for a, b in metrics(actual['validation'], rv['pred']).items() if a != 'eligible'})
            row.update({f'test_{a}': b for a, b in metrics(actual['test'], rt['pred']).items()})
            row['mean_neighbors_used'] = rt['used'][rt['used'] > 0].mean()
            retained = 100.0 if beta is None else 100 - repl[(repl['similarity'] == LABEL[name]) & (repl['beta'] == beta)]['replaced_%'].mean()
            row['top10_retained_%'] = retained
            grid_rows.append(row)
item_grid = pd.DataFrame(grid_rows)
item_grid.to_csv(OUT / 'item_based_config_grid.csv', index=False)
k10 = item_grid[item_grid['k'] == K][['similarity', 'beta', 'val_predicted', 'val_coverage_%', 'val_MAE', 'val_RMSE', 'test_predicted', 'test_coverage_%', 'test_MAE', 'test_RMSE', 'top10_retained_%']]
show(k10, 'case2_discount_results_k10.csv')
say()
chosen_beta, config = ({}, {})
for name in MEAS:
    same_pairs = np.all([~np.isnan(RES[name, b, K, 'validation']['pred']) for b in BETAS], axis=0)
    val_mae = {b: metrics(actual['validation'], RES[name, b, K, 'validation']['pred'], same_pairs)['MAE'] for b in BETAS}
    chosen_beta[name] = min(BETAS, key=lambda b: (round(val_mae[b], 12), b))
    base_pairs = same_pairs & ~np.isnan(RES[name, None, K, 'validation']['pred'])
    mae_none = metrics(actual['validation'], RES[name, None, K, 'validation']['pred'], base_pairs)['MAE']
    mae_beta = metrics(actual['validation'], RES[name, chosen_beta[name], K, 'validation']['pred'], base_pairs)['MAE']
    config[name] = None if mae_none <= mae_beta else chosen_beta[name]
    say(f'{LABEL[name]}: validation MAE on the {int(same_pairs.sum())} pairs predicted under every beta - ' + ', '.join((f'beta={b}: {val_mae[b]:.3f}' for b in BETAS)) + f' -> best beta = {chosen_beta[name]}; against no discounting (same pairs) {mae_none:.3f} vs {mae_beta:.3f} -> ' + ('no discounting is better' if config[name] is None else f'discounting with beta = {config[name]} is better'))
say('Selection criterion (Task 7): lowest validation MAE on the validation pairs predicted under every setting (ties: smaller beta). The test set is used only for reporting.')
hard_rows = []
for name in MEAS:
    for beta in BETAS:
        for which in ('validation', 'test'):
            res = predict(name, SIM[name], which, K, None, hard_min=beta)
            hard_rows.append({'similarity': LABEL[name], 'beta': beta, 'set': which, **{a: b for a, b in metrics(actual[which], res['pred']).items() if a != 'eligible'}})
hard = pd.DataFrame(hard_rows)
say()
say('If neighbors with fewer than beta common raters are removed (hard threshold) instead of only down-weighted, coverage changes as follows (k = 10):')
show(hard[hard['set'] == 'test'].drop(columns='set'), 'case2_hard_threshold_coverage.csv')
adj_hard = hard[(hard['similarity'] == LABEL['adj']) & (hard['set'] == 'test')].set_index('beta')['coverage_%']
say(f"Interpretation: multiplicative discounting keeps every positive similarity positive, so coverage stays at {item_grid[(item_grid['similarity'] == LABEL['adj']) & (item_grid['beta'] == 'none') & (item_grid['k'] == K)]['test_coverage_%'].iloc[0]:.2f}% for adjusted cosine; with a hard cut-off coverage falls to {adj_hard.loc[BETAS[0]]:.2f}% (beta = {BETAS[0]}) ... {adj_hard.loc[BETAS[-1]]:.2f}% (beta = {BETAS[-1]}).")
neg_rows = []
for name in MEAS:
    with np.errstate(invalid='ignore'):
        negative = eligible_all & (SIM[name] < 0)
    for beta in BETAS:
        after = SIM[name][negative] * np.minimum(CO[negative] / beta, 1.0)
        in_lists = int(sum(((SIM[name][r, LISTS[name, beta][i]] < 0).sum() for i, r in enumerate(target_rows))))
        neg_rows.append({'similarity': LABEL[name], 'beta': beta, 'negative_pairs': int(negative.sum()), 'mean_before': SIM[name][negative].mean() if negative.any() else np.nan, 'mean_after': after.mean() if negative.any() else np.nan, 'mean_abs_before': np.abs(SIM[name][negative]).mean() if negative.any() else np.nan, 'mean_abs_after': np.abs(after).mean() if negative.any() else np.nan, 'became_positive': int((after > 0).sum()), 'negative_in_top10_after': in_lists, 'undefined_pairs': int((eligible_all & np.isnan(SIM[name])).sum())})
say()
say('Task 9: effect of discounting on negative and undefined similarities (all eligible pairs of the requested items):')
show(pd.DataFrame(neg_rows), 'case2_negative_similarities.csv')
say('Handling: undefined similarities (zero denominator) stay NaN and can never be neighbors; only similarities > 0 are selected, so negative similarities are excluded from the neighbor lists and from the prediction both before and after discounting (DS is in (0, 1], so it never changes a sign - it only moves a negative value toward 0).')
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name in MEAS:
    sub = item_grid[(item_grid['similarity_key'] == name) & (item_grid['k'] == K)]
    order = [sub[sub['beta'].astype(str) == str(b)].iloc[0] for b in ['none'] + BETAS]
    axes[0].plot(range(5), [o['val_MAE'] for o in order], marker='o', label=f'{LABEL[name]} (validation)')
    axes[0].plot(range(5), [o['test_MAE'] for o in order], marker='s', linestyle='--', label=f'{LABEL[name]} (test)')
    axes[1].plot(range(5), [o['test_coverage_%'] for o in order], marker='o', label=LABEL[name])
for ax in axes:
    ax.set_xticks(range(5), ['none'] + [str(b) for b in BETAS])
    ax.set_xlabel('Discount threshold beta')
axes[0].set_ylabel('MAE on predicted pairs')
axes[0].set_title('Item-based MAE vs beta (k=10)')
axes[0].legend(fontsize=7)
axes[1].set_ylabel('Prediction coverage (%)')
axes[1].set_title('Item-based coverage vs beta (k=10)')
axes[1].legend()
plt.tight_layout()
plt.savefig(FIG / 'case2_mae_and_coverage_vs_beta.png', dpi=150)
plt.close()
say('Figure saved: figures/case2_mae_and_coverage_vs_beta.png.')
say()
say('Neighborhood size for the item-based configurations (each similarity with its validation-selected discounting):')
k_rows = []
for name in MEAS:
    for k in KS:
        row = item_grid[(item_grid['similarity_key'] == name) & (item_grid['beta'] == beta_name(config[name])) & (item_grid['k'] == k)].iloc[0]
        k_rows.append(row)
k_table = pd.DataFrame(k_rows)
show(k_table[['similarity', 'beta', 'k', 'val_coverage_%', 'val_MAE', 'test_coverage_%', 'test_MAE', 'test_RMSE', 'mean_neighbors_used']], 'case2_item_k_sweep.csv')
adj_k = k_table[k_table['similarity_key'] == 'adj']
say(f"Interpretation (adjusted cosine): validation MAE moves only between {adj_k['val_MAE'].min():.3f} and {adj_k['val_MAE'].max():.3f} over k = 5 ... 40, while the mean number of neighbors actually used at k = 40 is {adj_k[adj_k['k'] == 40]['mean_neighbors_used'].iloc[0]:.1f}: many users have rated fewer than 40 positively similar books, so k = 40 cannot add evidence beyond that and k is only an upper limit.")
best_k = {name: min(KS, key=lambda k: (round(k_table[(k_table['similarity_key'] == name) & (k_table['k'] == k)]['val_MAE'].iloc[0], 12), k)) for name in MEAS}
say('Best k on validation MAE: ' + ', '.join((f'{LABEL[n]}: k = {best_k[n]}' for n in MEAS)))
item_best = (config['adj'], best_k['adj'])
say(f'Best item-based configuration (adjusted cosine, the item-based measure of this assignment): beta = {beta_name(item_best[0])}, k = {item_best[1]}.')
say()
say('Task 5: best user-based vs best item-based configuration on identical eligible test observations (coverage of each method is reported separately).')
item_res = RES['adj', item_best[0], item_best[1], 'test']
item_pred_best = item_res['pred']
both5 = ~np.isnan(item_pred_best) & ~np.isnan(user_pred)
rows5 = []
for label, pred, own_used in [(f'item-based adjusted cosine (beta={beta_name(item_best[0])}, k={item_best[1]})', item_pred_best, item_res['used']), (f"user-based {best_user['similarity']} (beta={ub_beta}, k={best_user['k']})", user_pred, user_used)]:
    own, common = (metrics(actual['test'], pred), metrics(actual['test'], pred, both5))
    rows5.append({'method': label, 'eligible': own['eligible'], 'predicted': own['predicted'], 'overall_coverage_%': own['coverage_%'], 'MAE_own': own['MAE'], 'RMSE_own': own['RMSE'], 'common_pairs': int(both5.sum()), 'MAE_common': common['MAE'], 'RMSE_common': common['RMSE'], 'mean_neighbors_used': own_used[own_used > 0].mean()})
table5 = pd.DataFrame(rows5)
show(table5, 'case2_best_user_vs_best_item.csv')
paired = np.abs(actual['test'] - item_pred_best)[both5] - np.abs(actual['test'] - user_pred)[both5]
low, high = paired_bootstrap(paired)
wins, losses = (int((paired < 0).sum()), int((paired > 0).sum()))
say(f'Paired comparison on the {int(both5.sum())} common requests: item-based is closer to the true rating in {wins}, user-based in {losses}, ties {int((paired == 0).sum())}; mean difference in absolute error (item - user) = {paired.mean():+.3f}, 95% bootstrap interval [{low:+.3f}, {high:+.3f}] (seed {SEED}). ' + ('The interval excludes 0: ' + ('item-based' if high < 0 else 'user-based') + ' is reliably more accurate on these requests.' if high < 0 or low > 0 else 'The interval contains 0, so the accuracy difference is not reliable on this sample.'))
say()
say('Task 6: is item-based discounting more effective for popular items than for infrequently rated items?')
say("Descriptive analysis on the validation + test requests (no selection is made from it). Requests are split into thirds by the training popularity of the requested item; 'effect' = MAE without discounting minus MAE with the validation-selected beta, on requests predicted both ways (positive = discounting helps).")
beta_used = chosen_beta['adj']
pool_item = np.concatenate([REQ['validation']['item'], REQ['test']['item']])
pool_actual = np.concatenate([actual['validation'], actual['test']])
pred_none = np.concatenate([RES['adj', None, K, w]['pred'] for w in ('validation', 'test')])
pred_beta = np.concatenate([RES['adj', beta_used, K, w]['pred'] for w in ('validation', 'test')])
ds_beta = np.concatenate([RES['adj', beta_used, K, w]['mean_ds'] for w in ('validation', 'test')])
popularity = item_count[pool_item]
cut = np.quantile(popularity, [1 / 3, 2 / 3])
band = np.where(popularity <= cut[0], 'rare (lowest third)', np.where(popularity <= cut[1], 'medium', 'popular (highest third)'))
rows6b = []
for label in ('rare (lowest third)', 'medium', 'popular (highest third)'):
    pick = (band == label) & ~np.isnan(pred_none) & ~np.isnan(pred_beta)
    mae0, mae1 = (np.abs(pool_actual[pick] - pred_none[pick]).mean(), np.abs(pool_actual[pick] - pred_beta[pick]).mean())
    rows6b.append({'item_popularity': label, 'training_ratings_range': f'{popularity[band == label].min()}-{popularity[band == label].max()}', 'requests': int((band == label).sum()), 'predicted_both_ways': int(pick.sum()), 'MAE_no_discount': mae0, f'MAE_beta_{beta_used}': mae1, 'effect_on_MAE': mae0 - mae1, 'mean_prediction_change': np.abs(pred_none[pick] - pred_beta[pick]).mean(), 'mean_DS_of_used_neighbors': np.nanmean(ds_beta[pick])})
effect = pd.DataFrame(rows6b)
show(effect, 'case2_popular_vs_rare.csv', digits=3)
rare_row, pop_row = (effect.iloc[0], effect.iloc[2])
list_effect = repl[repl['similarity'] == LABEL['adj']].groupby('group')['replaced_%'].mean()
say(f"Top-10 lists (20 target items, adjusted cosine, mean over betas): {list_effect['infrequent']:.1f}% of the neighbors of infrequent items are replaced by discounting versus {list_effect['frequent']:.1f}% for frequent items.")
more_effective = 'popular' if pop_row['effect_on_MAE'] > rare_row['effect_on_MAE'] else 'infrequently rated'
say(f"Interpretation: with beta = {beta_used} the neighbors of rare items keep on average {rare_row['mean_DS_of_used_neighbors']:.2f} of their weight versus {pop_row['mean_DS_of_used_neighbors']:.2f} for popular items, and the effect on MAE is {rare_row['effect_on_MAE']:+.3f} for rare and {pop_row['effect_on_MAE']:+.3f} for popular items. In this data discounting is more effective for {more_effective} items" + (' (the gains are small, so the evidence is weak).' if max(abs(rare_row['effect_on_MAE']), abs(pop_row['effect_on_MAE'])) < 0.01 else '.'))
plt.figure(figsize=(7, 4.5))
plt.bar(range(3), effect['effect_on_MAE'])
plt.xticks(range(3), ['rare', 'medium', 'popular'])
plt.axhline(0, color='black', linewidth=0.8)
plt.xlabel('Popularity of the requested item')
plt.ylabel(f'MAE(no discount) - MAE(beta={beta_used})')
plt.title('Item-based discounting: effect on MAE by item popularity')
plt.tight_layout()
plt.savefig(FIG / 'case2_discounting_popular_vs_rare.png', dpi=150)
plt.close()
say('Figure saved: figures/case2_discounting_popular_vs_rare.png.')
say()
say('Q2.11 - Why might an item-based method provide more stable recommendations while still producing inaccurate predictions for particular users?')
say("Stable: an item neighborhood is built from ALL users who rated both items, so it changes little when a few ratings change, and one user's new rating hardly moves it. Inaccurate for a particular user: the prediction only uses that user's OWN ratings of the neighbor items. If the user has rated few similar items, rates inconsistently, or does not follow the crowd's pattern, the stable neighborhood is simply the wrong evidence for that person.")
item_overlap = CO[target_rows][eligible_all[target_rows]]
say(f'Evidence 1 - evidence behind a similarity: an eligible item pair of the target items has a median of {np.median(item_overlap):.0f} (mean {item_overlap.mean():.1f}) common raters, an eligible target-user/candidate-user pair a median of {np.median(user_overlap):.0f} (mean {user_overlap.mean():.1f}) co-rated books.')

def mean_change(a, b):
    both_ = ~np.isnan(a) & ~np.isnan(b)
    return np.abs(a[both_] - b[both_]).mean()
stab_beta = BETAS[-1]
stability_rows = [{'family': 'item-based adjusted cosine', f'change_when_discounting_beta_{stab_beta}': mean_change(RES['adj', None, K, 'test']['pred'], RES['adj', stab_beta, K, 'test']['pred']), f'change_k10_to_k40_beta_{stab_beta}': mean_change(RES['adj', stab_beta, 10, 'test']['pred'], RES['adj', stab_beta, 40, 'test']['pred'])}, {'family': 'user-based mean-centered cosine', f'change_when_discounting_beta_{stab_beta}': mean_change(user_wide[f'pred_mcs_none_{K}'].to_numpy(), user_wide[f'pred_mcs_{stab_beta}_{K}'].to_numpy()), f'change_k10_to_k40_beta_{stab_beta}': mean_change(user_wide[f'pred_mcs_{stab_beta}_10'].to_numpy(), user_wide[f'pred_mcs_{stab_beta}_40'].to_numpy())}]
stability_table = pd.DataFrame(stability_rows)
say('Evidence 2 - stability of the PREDICTIONS (mean absolute change of the predicted rating on the test requests when the setting changes):')
show(stability_table, 'q211_prediction_stability.csv', digits=3)
i_row, u_row = (stability_table.iloc[0], stability_table.iloc[1])
more_stable = i_row.iloc[1] < u_row.iloc[1] and i_row.iloc[2] < u_row.iloc[2]
say('Interpretation: ' + ('the item-based predictions move less than the user-based ones under both changes, which supports the claim that item-based recommendations are the more stable ones.' if more_stable else 'in this data the item-based predictions are not clearly more stable than the user-based ones, so the stability claim is only partly supported here.'))
say(f"Note on the top-10 NEIGHBOR lists: under discounting {repl[repl['similarity'] == LABEL['adj']]['replaced_%'].mean():.1f}% of the item neighbors (adjusted cosine) and {user_repl[user_repl['similarity'] == 'mean-centered cosine']['replaced_%'].mean():.1f}% of the user neighbors (mean-centered cosine) are replaced, so the lists themselves are not stable for either family because the undiscounted lists are dominated by tiny-overlap pairs.")
per_user = pd.DataFrame({'target_user': user_wide['target_user'], 'group': detail['group'], 'item_abs_error': np.abs(actual['test'] - item_pred_best), 'user_abs_error': np.abs(actual['test'] - user_pred), 'item_neighbors': item_res['used']})
per_user = per_user.dropna(subset=['item_abs_error']).groupby(['target_user', 'group']).agg(requests=('item_abs_error', 'size'), item_MAE=('item_abs_error', 'mean'), user_MAE=('user_abs_error', 'mean'), mean_item_neighbors=('item_neighbors', 'mean')).reset_index()
position_of_user = dict(zip(targets['user_id'], tpos))
per_user['rating_std'] = [user_std[position_of_user[u]] for u in per_user['target_user']]
per_user['training_ratings'] = [int(user_count[position_of_user[u]]) for u in per_user['target_user']]
per_user.to_csv(OUT / 'q211_per_user_errors.csv', index=False)
rho_std = per_user['item_MAE'].corr(per_user['rating_std'], method='spearman')
rho_n = per_user['item_MAE'].corr(per_user['training_ratings'], method='spearman')
say(f"Evidence 3 - per-user accuracy of the best item-based configuration: MAE ranges from {per_user['item_MAE'].min():.2f} to {per_user['item_MAE'].max():.2f} across the 30 target users (Spearman with the user's rating standard deviation {rho_std:.2f}, with the number of training ratings {rho_n:.2f}). The five least accurate users:")
show(per_user.sort_values('item_MAE', ascending=False).head(5), None)
say()
say('Q2.12 - If item-based CF achieves lower MAE but substantially lower coverage than user-based CF, can it automatically be considered the better algorithm?')
say('No. MAE is computed only on the requests a method manages to answer, and a method can lower its MAE just by refusing the hard requests (those with weak evidence). A fair comparison needs the coverage next to the error, and the MAE of both methods on the SAME requests.')
hard_cov = hard[(hard['similarity'] == LABEL['adj']) & (hard['set'] == 'test') & (hard['beta'] == BETAS[-1])].iloc[0]
res_hard = predict('adj', SIM['adj'], 'test', K, None, hard_min=BETAS[-1])
plain_pred = RES['adj', None, K, 'test']['pred']
covered = ~np.isnan(res_hard['pred']) & ~np.isnan(plain_pred) & ~np.isnan(user_pred)
mae_all = np.abs(actual['test'] - plain_pred)[~np.isnan(plain_pred)].mean()
mae_subset = np.abs(actual['test'] - plain_pred)[covered].mean()
mae_hard = np.abs(actual['test'] - res_hard['pred'])[covered].mean()
mae_user_subset = np.abs(actual['test'] - user_pred)[covered].mean()
say(f"Illustration with the hard threshold beta = {BETAS[-1]} (adjusted cosine, k = 10): coverage drops from {m_item['coverage_%']:.1f}% to {hard_cov['coverage_%']:.1f}% and MAE goes from {mae_all:.3f} to {mae_hard:.3f}.")
say(f"Of the {mae_all - mae_hard:.3f} drop, {mae_all - mae_subset:.3f} is only the effect of dropping the {n_test - int(covered.sum())} hardest requests (the same method without the threshold has MAE {mae_subset:.3f} on the {int(covered.sum())} requests that remain) and {mae_subset - mae_hard:.3f} comes from the changed neighbors. The best user-based method has MAE {mae_user_subset:.3f} on exactly those requests, so the thresholded item-based method is {('ahead of' if mae_hard < mae_user_subset else 'still behind')} it on the common subset - and it gives no answer for the other {n_test - int(covered.sum())} requests.")
say(f"In this data the best item-based and user-based configurations have coverage {table5.loc[0, 'overall_coverage_%']:.1f}% and {table5.loc[1, 'overall_coverage_%']:.1f}% respectively, so the situation of the question does not occur for them; the answer above is the general rule that is followed in the recommendation below.")
say()
say('=' * 100)
say('SECTION TWO DELIVERABLES - CONSOLIDATED COMPARISON AND RECOMMENDATION')
say('=' * 100)
user_grid['beta'] = user_grid['beta'].astype(str).map(lambda v: 'none' if v == 'none' else int(float(v)))
user_grid.insert(0, 'family', 'user-based')
user_repl_summary = user_repl.groupby(['similarity', 'beta'])['replaced_%'].mean()
user_grid['top10_retained_%'] = [100.0 if b == 'none' else 100 - user_repl_summary.loc[s, b] for s, b in zip(user_grid['similarity'], user_grid['beta'])]
full = pd.concat([user_grid, item_grid], ignore_index=True)
full['without_or_with_weighting'] = np.where(full['beta'] == 'none', 'without significance weighting', 'with significance weighting')
full.to_csv(OUT / 'consolidated_comparison_all_configurations.csv', index=False)
say(f"All {len(full)} configurations (6 similarity methods x no discount + 4 betas x 4 neighborhood sizes) are in consolidated_comparison_all_configurations.csv (validation columns are for selection, test columns for reporting, MAE/RMSE on each configuration's own predictions, coverage separately).")
heads = []
for (family, similarity), part in full.groupby(['family', 'similarity'], sort=False):
    allowed = part[part['val_coverage_%'] >= part['val_coverage_%'].max() - 2.0]
    plain = part[(part['beta'] == 'none') & (part['k'] == K)].iloc[0].copy()
    plain['role'] = 'no weighting, k=10'
    best_row_of_method = allowed.sort_values(['val_MAE', 'k'], kind='mergesort').iloc[0].copy()
    best_row_of_method['role'] = 'validation-best'
    heads += [plain, best_row_of_method]
headline = pd.DataFrame(heads).reset_index(drop=True)
common_mask = np.ones(n_test, dtype=bool)
headline_preds = []
for _, row in headline.iterrows():
    if row['family'] == 'user-based':
        pred = user_wide[f"pred_{row['similarity_key']}_{row['beta']}_{int(row['k'])}"].to_numpy()
    else:
        pred = RES[row['similarity_key'], None if row['beta'] == 'none' else int(row['beta']), int(row['k']), 'test']['pred']
    headline_preds.append(pred)
    common_mask &= ~np.isnan(pred)
headline['test_MAE_common'] = [metrics(actual['test'], p, common_mask)['MAE'] for p in headline_preds]
headline['test_RMSE_common'] = [metrics(actual['test'], p, common_mask)['RMSE'] for p in headline_preds]
say()
say(f"Headline table: for each of the six methods the undiscounted k=10 row and its validation-best row. *_common columns use the {int(common_mask.sum())} of {n_test} test requests that EVERY listed row predicts, so they are directly comparable; test_MAE / test_coverage use each row's own predictions.")
cols = ['family', 'similarity', 'role', 'beta', 'k', 'val_MAE', 'val_coverage_%', 'test_MAE', 'test_RMSE', 'test_coverage_%', 'test_MAE_common', 'test_RMSE_common', 'top10_retained_%', 'predict_seconds']
show(headline[cols], 'consolidated_comparison_headline.csv')
mean_raters_of_item = item_count[REQ['test']['item']].mean()
mean_items_of_user = user_count[REQ['test']['user']].mean()
cost = pd.DataFrame([{'family': 'user-based', 'similarity_values_computed_here': int(user_cost['similarity_values_computed']), 'stage_seconds_similarity': user_cost['similarity_seconds_for_30_targets'], 'similarity_rows': 30, 'seconds_per_row': user_cost['similarity_seconds_for_30_targets'] / 30, 'seconds_per_million_values': user_cost['similarity_seconds_for_30_targets'] / user_cost['similarity_values_computed'] * 1000000.0, 'full_similarity_matrix_pairs': m_all * (m_all - 1) // 2, 'lookups_per_request_on_demand': mean_raters_of_item}, {'family': 'item-based', 'similarity_values_computed_here': int(nq * (n_all - 1)), 'stage_seconds_similarity': SIM_SECONDS, 'similarity_rows': nq, 'seconds_per_row': SIM_SECONDS / nq, 'seconds_per_million_values': SIM_SECONDS / (nq * (n_all - 1)) * 1000000.0, 'full_similarity_matrix_pairs': n_all * (n_all - 1) // 2, 'lookups_per_request_on_demand': mean_items_of_user}])
say()
say('Computational cost (similarity stage; the user-based figures are the baseline above, 3 similarities for the 30 target users; the item-based run computes 3 similarities for every requested item):')
show(cost, 'consolidated_computational_cost.csv', digits=2)
say(f'Offline, the full item-item matrix needs {n_all * (n_all - 1) // 2:,} pair similarities versus {m_all * (m_all - 1) // 2:,} for the user-user matrix ({m_all * (m_all - 1) / 2 / (n_all * (n_all - 1) / 2):.0f} times more). Online, one request needs about {mean_items_of_user:.0f} item-similarity lookups (the items the user has rated) versus {mean_raters_of_item:.0f} user-similarity lookups (the users who rated the item). Measured seconds depend on how many values were computed, so the per-million figure is the comparable one; theoretical pair counts and measured time are different things and are reported separately.')
say()
say('Neighbor stability (top-10 neighbors kept after discounting; user-based over the 30 target users, item-based over the 20 target items):')
stability = full[(full['k'] == K) & (full['beta'] != 'none')].pivot_table(index=['family', 'similarity'], columns='beta', values='top10_retained_%').reset_index()
show(stability, 'consolidated_neighbor_stability.csv')
say()
best_item_row = full[(full['family'] == 'item-based') & (full['similarity_key'] == 'adj') & (full['beta'] == beta_name(item_best[0])) & (full['k'] == item_best[1])].iloc[0]
best_user_row = full[(full['family'] == 'user-based') & (full['similarity_key'] == best_user['similarity_key']) & (full['beta'] == ub_beta) & (full['k'] == int(best_user['k']))].iloc[0]

def predictions_of(row, which='test'):
    if row['family'] == 'user-based':
        frame = user_wide if which == 'test' else user_wide_val
        return frame[f"pred_{row['similarity_key']}_{row['beta']}_{int(row['k'])}"].to_numpy()
    return RES[row['similarity_key'], None if row['beta'] == 'none' else int(row['beta']), int(row['k']), which]['pred']
allowed = full[full['val_coverage_%'] >= full['val_coverage_%'].max() - 2.0]
leader = allowed.sort_values(['val_MAE', 'predict_seconds'], kind='mergesort').iloc[0]
near = allowed[(allowed['family'] == best_user_row['family']) & (allowed['similarity_key'] == best_user_row['similarity_key']) & (allowed['beta'] == best_user_row['beta']) & (allowed['k'] == best_user_row['k']) & (allowed['val_MAE'] <= leader['val_MAE'] + 0.001)]
if leader['family'] == 'user-based' and len(near):
    leader = near.iloc[0]
say('RECOMMENDATION')
say(f'Step 1 - most accurate on validation data among the {len(allowed)} configurations whose validation coverage is within 2 points of the best coverage (MAE is never compared across different coverages; differences below 0.001 count as ties):')
say(f"  {leader['family']} {leader['similarity']}, beta = {leader['beta']}, k = {int(leader['k'])}: validation MAE {leader['val_MAE']:.3f}, test MAE {leader['test_MAE']:.3f}, test coverage {leader['test_coverage_%']:.2f}%.")
say(f"  Best item-based (adjusted cosine): beta = {best_item_row['beta']}, k = {int(best_item_row['k'])}: validation MAE {best_item_row['val_MAE']:.3f}, test MAE {best_item_row['test_MAE']:.3f}, coverage {best_item_row['test_coverage_%']:.2f}%.")
say(f"  Best user-based: {best_user_row['similarity']}, beta = {best_user_row['beta']}, k = {int(best_user_row['k'])}: validation MAE {best_user_row['val_MAE']:.3f}, test MAE {best_user_row['test_MAE']:.3f}, coverage {best_user_row['test_coverage_%']:.2f}%.")
if leader['family'] == 'user-based':
    challenger = best_item_row
    v_ok = ~np.isnan(predictions_of(leader, 'validation')) & ~np.isnan(predictions_of(challenger, 'validation'))
    v_diff = np.abs(actual['validation'] - predictions_of(challenger, 'validation'))[v_ok] - np.abs(actual['validation'] - predictions_of(leader, 'validation'))[v_ok]
    v_low, v_high = paired_bootstrap(v_diff)
    tied = v_low <= 0 <= v_high
    say(f"Step 2 - is the leader's advantage over the best item-based configuration reliable? Paired difference in absolute error on {int(v_ok.sum())} validation requests (item - user): {v_diff.mean():+.3f}, 95% bootstrap interval [{v_low:+.3f}, {v_high:+.3f}] (seed {SEED}) -> " + ('the interval contains 0, so the two are statistically tied on validation data.' if tied else 'the leader is reliably more accurate.'))
    recommended, rival = (challenger, leader) if tied else (leader, challenger)
    say('Step 3 - tie rule: when two families are tied on accuracy, take the cheaper one (the item-item matrix is far smaller and a request needs far fewer similarity lookups; see the cost table).' if tied else 'Step 3 - no tie, so the most accurate configuration is recommended.')
else:
    recommended, rival = (leader, best_user_row)
    say('Step 2 - the item-based configuration is both the most accurate and the cheaper family, so it is recommended directly.')
say(f"Recommended: {recommended['family']} {recommended['similarity']}, beta = {recommended['beta']}, k = {int(recommended['k'])} - validation MAE {recommended['val_MAE']:.3f}, test MAE {recommended['test_MAE']:.3f}, test RMSE {recommended['test_RMSE']:.3f}, test coverage {recommended['test_coverage_%']:.2f}%. The test set was used only to report this result.")
failure_frames = []
for label, row in (('recommended', recommended), ('rival', rival)):
    pred = predictions_of(row)
    own = ~np.isnan(pred)
    err = np.where(own, np.abs(actual['test'] - pred), np.nan)
    worst = np.argsort(-np.where(own, err, -1))[:8]
    failure_frames.append(pd.DataFrame({'configuration': f"{label}: {row['family']} {row['similarity']} beta={row['beta']} k={int(row['k'])}", 'target_user': user_wide['target_user'].to_numpy()[worst], 'book_id': user_wide['book_id'].to_numpy()[worst], 'actual': actual['test'][worst], 'prediction': pred[worst], 'abs_error': err[worst], 'user_mean': mu[REQ['test']['user'][worst]], 'user_rating_std': user_std[REQ['test']['user'][worst]], 'item_training_ratings': item_count[REQ['test']['item'][worst]].astype(int), 'item_training_mean': item_mean[REQ['test']['item'][worst]]}))
failures = pd.concat(failure_frames)
say()
say('Strongest observed failure cases (the 8 largest absolute errors of each configuration; also in consolidated_failure_cases.csv):')
show(failures, 'consolidated_failure_cases.csv', max_rows=16)
worst_pred_error = failures.groupby('configuration')['abs_error'].mean()
rec_users = failures[failures['configuration'].str.startswith('recommended')]
say(f"Pattern: in the recommended configuration the failures have true ratings {rec_users['actual'].min():.0f}-{rec_users['actual'].max():.0f} against predictions {rec_users['prediction'].min():.1f}-{rec_users['prediction'].max():.1f}; the users' own means are {rec_users['user_mean'].min():.2f}-{rec_users['user_mean'].max():.2f}, so the largest errors are low ratings predicted near the user's high average (a rating far below the user's habit cannot be anticipated from similar items)." if (rec_users['actual'] < rec_users['prediction']).mean() >= 0.5 else f"Pattern: in the recommended configuration the failures have true ratings {rec_users['actual'].min():.0f}-{rec_users['actual'].max():.0f} against predictions {rec_users['prediction'].min():.1f}-{rec_users['prediction'].max():.1f}; here the model under-predicts unusually high ratings.")
plt.figure(figsize=(8, 5))
for label, name, beta in [(f'item-based adjusted cosine (beta={beta_name(item_best[0])})', 'adj', config['adj'])]:
    sub = full[(full['family'] == 'item-based') & (full['similarity_key'] == name) & (full['beta'] == beta_name(beta))].sort_values('k')
    plt.plot(sub['k'], sub['test_MAE'], marker='o', label=label + ' - test')
    plt.plot(sub['k'], sub['val_MAE'], marker='o', linestyle='--', label=label + ' - validation')
sub = full[(full['family'] == 'user-based') & (full['similarity_key'] == best_user['similarity_key']) & (full['beta'] == ub_beta)].sort_values('k')
plt.plot(sub['k'], sub['test_MAE'], marker='s', label=f"user-based {best_user['similarity']} (beta={ub_beta}) - test")
plt.plot(sub['k'], sub['val_MAE'], marker='s', linestyle='--', label=f"user-based {best_user['similarity']} (beta={ub_beta}) - validation")
plt.xscale('log')
plt.xticks(KS, [str(k) for k in KS])
plt.xlabel('Neighborhood size k (maximum number of neighbors)')
plt.ylabel('MAE on predicted pairs')
plt.title('Best item-based vs best user-based: MAE against neighborhood size')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / 'consolidated_mae_vs_k.png', dpi=150)
plt.close()
say('Figure saved: figures/consolidated_mae_vs_k.png.')
say()
say('WHICH COMBINATION OF SIMILARITY MEASURE, DISCOUNT THRESHOLD AND NEIGHBORHOOD SIZE IS MOST APPROPRIATE FOR THE SELECTED DATASET, AND WHY?')
say(f"Answer: {recommended['family']} {recommended['similarity']} with beta = {recommended['beta']} and k = {int(recommended['k'])}.")
rec_pred, rival_pred = (predictions_of(recommended), predictions_of(rival))
both_rec = ~np.isnan(rec_pred) & ~np.isnan(rival_pred)
rec_vs_other = np.abs(actual['test'] - rec_pred)[both_rec] - np.abs(actual['test'] - rival_pred)[both_rec]
r_low, r_high = paired_bootstrap(rec_vs_other)
same_family = full[(full['family'] == recommended['family']) & (full['similarity'] == recommended['similarity']) & (full['beta'] == recommended['beta'])].sort_values('k')
plain_row = full[(full['family'] == recommended['family']) & (full['similarity'] == recommended['similarity']) & (full['beta'] == 'none') & (full['k'] == recommended['k'])].iloc[0]
say(f"1. Accuracy: validation MAE {recommended['val_MAE']:.3f}, test MAE {recommended['test_MAE']:.3f} / RMSE {recommended['test_RMSE']:.3f} at {recommended['test_coverage_%']:.1f}% coverage. Against the {rival['family']} alternative ({rival['similarity']}, beta = {rival['beta']}, k = {int(rival['k'])}) the paired test difference in absolute error on {int(both_rec.sum())} common requests is {rec_vs_other.mean():+.3f} (95% interval [{r_low:+.3f}, {r_high:+.3f}]) - " + ('a reliable difference.' if r_high < 0 or r_low > 0 else 'no reliable difference, so the choice rests on cost.'))
say(f'2. Discounting: ' + ('no weighting was needed for this method.' if recommended['beta'] == 'none' else f"beta = {recommended['beta']} down-weights neighbors with fewer than {recommended['beta']} common raters/co-rated items; the same method without weighting has validation MAE {plain_row['val_MAE']:.3f} against {recommended['val_MAE']:.3f}, because undiscounted top neighbors are dominated by perfect similarities from a handful of raters."))
say('3. Neighborhood size: k is only a maximum; validation MAE of the same method for k = ' + ', '.join((f"{int(r['k'])}: {r['val_MAE']:.3f}" for _, r in same_family.iterrows())) + '. The differences between sizes are small compared with the effect of the similarity and of beta, so a moderate k that is actually filled is enough.')
say(f"4. Cost: the item-item matrix is {m_all * (m_all - 1) / 2 / (n_all * (n_all - 1) / 2):.0f} times smaller than the user-user matrix and a request needs about {mean_items_of_user:.0f} item-similarity lookups versus {mean_raters_of_item:.0f} user-similarity lookups; the recommended method is the {('cheaper' if recommended['family'] == 'item-based' else 'more expensive')} family.")
say(f"5. Limits: 30 target users and {n_test} test requests are a small sample, the target users have {targets['training_ratings'].min()}-{targets['training_ratings'].max()} training ratings (Goodbooks users rate at most 200 books), and the choice was made on validation data from the same 30 users, so differences of a few hundredths of a rating point should not be over-interpreted.")
say()
say('REQUIRED OUTPUT MAP (assignment section 8): R5 item-based CF -> case1_*.csv, case2_*.csv; R4 significance weighting -> case2_*.csv; R9 final comparison -> consolidated_*.csv; figures in', FIG)
log.close()
