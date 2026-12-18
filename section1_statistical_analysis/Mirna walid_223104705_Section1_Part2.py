"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 1, Part 2:  Co-Rating Evidence and Similarity Reliability

Student ID : 223104705
Full name  : Mirna Walid
Track      : AIS

"""
import os
import builtins
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "ratings.csv"
RESULTS_ROOT = PROJECT_ROOT / "results" / "section 1 results"

SEED = 425
LOW_MIN, LOW_MAX = 2, 5
HIGH_MIN = 15
HIGH_COSINE = 0.95
HIGH_JACCARD = 0.10
LOW_JACCARD = 0.02
HIGH_AGREEMENT = 0.5
SETUP_DIR = RESULTS_ROOT / "shared_setup"
PART2_DIR = RESULTS_ROOT / "section1_part2"
FIGURE_DIR = RESULTS_ROOT / "figures"
for folder in (SETUP_DIR, PART2_DIR, FIGURE_DIR):
    folder.mkdir(parents=True, exist_ok=True)
split_file = SETUP_DIR / "split_assignments.csv"
target_file = SETUP_DIR / "target_users.csv"
log_file = open(PART2_DIR / "results.txt", "w", encoding="utf-8")



def say(*args):
    builtins.print(*args)
    builtins.print(*args, file=log_file)


def display(obj):
    say(obj.to_string() if hasattr(obj, "to_string") else obj)


def require(condition, message):
    if not condition:
        log_file.close()
        raise SystemExit("ERROR: " + message)


def save(frame, name, digits=2):
    frame.to_csv(PART2_DIR / name)
    display(frame.round(digits))


def pick(pool, by, ascending, count=5):
    pool = pool.sort_values(by, ascending=ascending, kind="mergesort")
    chosen = pool.drop_duplicates("target_user").head(count)
    chosen = pd.concat([chosen, pool.drop(chosen.index).head(count - len(chosen))]).reset_index(drop=True)
    if len(chosen) < count:
        say(f"NOTE: only {len(chosen)} pairs satisfy the definition (requested {count}). All of them are shown; no pair was invented and the thresholds were not changed, "
            "so fewer than the requested number of examples can be documented for this dataset.")
    return chosen


def cosine_of(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    return a @ b / (np.sqrt(a @ a) * np.sqrt(b @ b))


def reserve(role, order, quota, label, user_left, item_left):
    users, items = user_codes.tolist(), item_codes.tolist()
    taken = 0
    for idx in order:
        if taken == quota:
            break
        if role[idx] == 0 and user_left[users[idx]] > 1 and item_left[items[idx]] > 1:
            role[idx] = label
            user_left[users[idx]] -= 1
            item_left[items[idx]] -= 1
            taken += 1
    return taken


require(DATASET_PATH.exists(), f"Shared dataset not found at {DATASET_PATH}")
raw = pd.read_csv(DATASET_PATH)
valid = raw.dropna().loc[lambda d: d["rating"].between(1, 5) & (d["rating"] % 1 == 0)]
data = valid.drop_duplicates(["user_id", "book_id"], keep="last").sort_values(["user_id", "book_id"]).reset_index(drop=True)
say(f"Cleaning: {len(raw):,} rows, {len(raw) - len(valid):,} invalid rows removed (missing or rating not an integer in 1-5), "
    f"{len(valid) - len(data):,} duplicate user-book rows removed (the last record is kept); {len(data):,} ratings remain.")
say(f"Random seed {SEED}; test ratings are drawn at random without replacement, skipping a rating if its user or book would have no other rating left; "
    "validation is drawn from the remainder the same way, so every user and book keeps at least one training rating.")
user_codes, user_ids = pd.factorize(data["user_id"], sort=True)
item_codes, item_ids = pd.factorize(data["book_id"], sort=True)
total, m_all, n_all = len(data), len(user_ids), len(item_ids)
set_names = ["training", "validation", "test"]

n_test = round(0.20 * total)
n_validation = round(0.20 * (total - n_test))
if split_file.exists():
    saved = pd.read_csv(split_file)
    require(len(saved) == total and (saved["user_id"].to_numpy() == data["user_id"].to_numpy()).all()
            and (saved["book_id"].to_numpy() == data["book_id"].to_numpy()).all(), "saved split does not match the ratings data")
    role = saved["set"].map({name: k for k, name in enumerate(set_names)}).to_numpy()
    require(not np.isnan(role.astype(float)).any(), "saved split contains unknown set labels")
    say("Split loaded from", split_file)
else:
    rng = np.random.default_rng(SEED)
    role = np.zeros(total, dtype=np.int8)
    user_left, item_left = np.bincount(user_codes).tolist(), np.bincount(item_codes).tolist()
    reserve(role, rng.permutation(total).tolist(), n_test, 2, user_left, item_left)
    reserve(role, rng.permutation(total).tolist(), n_validation, 1, user_left, item_left)
    pd.DataFrame({"user_id": data["user_id"], "book_id": data["book_id"],
                  "set": pd.Series(role).map(dict(enumerate(set_names)))}).to_csv(split_file, index=False)
    say("Split created and saved to", split_file)

train, validation, test = role == 0, role == 1, role == 2
require(test.sum() == n_test, f"test set has {test.sum():,} ratings but exactly {n_test:,} (20% of {total:,}) are required")
require(validation.sum() == n_validation, f"validation set has {validation.sum():,} ratings but exactly {n_validation:,} (20% of the remaining {total - n_test:,}) are required")
require(train.sum() == total - n_test - n_validation, "training set size is inconsistent")
require(np.isin(user_codes[test], user_codes[train]).all(), "a test user is missing from the training set")
require(np.isin(item_codes[test], item_codes[train]).all(), "a test item is missing from the training set")
split_summary = pd.DataFrame({"required": [total - n_test - n_validation, n_validation, n_test, total],
                              "actual": [train.sum(), validation.sum(), test.sum(), total],
                              "share_%": np.array([train.sum(), validation.sum(), test.sum(), total]) / total * 100},
                             index=["training", "validation", "test", "total"])
split_summary.to_csv(SETUP_DIR / "split_summary.csv")
display(split_summary.round(2))

R_train = sp.csr_matrix((data["rating"].to_numpy()[train], (user_codes[train], item_codes[train])), shape=(m_all, n_all))
B_train = R_train.copy()
B_train.data[:] = 1.0
train_counts = np.bincount(user_codes[train], minlength=m_all)
test_counts = np.bincount(user_codes[test], minlength=m_all)
say(f"Training matrix: {m_all:,} users x {n_all:,} books, {R_train.nnz:,} observed ratings")

eligible = np.where((train_counts >= 20) & (test_counts >= 10))[0]
eligible = eligible[np.argsort(train_counts[eligible], kind="mergesort")]
groups = np.array_split(eligible, 3)
require(len(eligible) >= 30 and all(len(g) >= 10 for g in groups), "fewer than 30 eligible target users")
group_label = np.full(m_all, "", dtype=object)
for label, members in zip(["Low", "Medium", "High"], groups):
    group_label[members] = label
if target_file.exists():
    targets = pd.read_csv(target_file)
    say("Target users loaded from", target_file)
else:
    target_rng = np.random.default_rng(SEED)
    picked = np.concatenate([np.sort(target_rng.choice(g, size=10, replace=False)) for g in groups])
    targets = pd.DataFrame({"user_id": user_ids[picked], "activity_group": group_label[picked],
                            "training_ratings": train_counts[picked], "test_ratings": test_counts[picked]})
    targets.to_csv(target_file, index=False)
    say(f"{len(eligible):,} users have at least 20 training and 10 test ratings; 30 target users saved to", target_file)
require(len(targets) == 30 and targets["user_id"].is_unique, "target file must contain 30 distinct users")
target_positions = np.searchsorted(user_ids, targets["user_id"].to_numpy())
require((user_ids[np.minimum(target_positions, m_all - 1)] == targets["user_id"].to_numpy()).all(), "a target user is not in the ratings data")
require((train_counts[target_positions] >= 20).all() and (test_counts[target_positions] >= 10).all(),
        "a target user has fewer than 20 training or 10 test ratings")
require((targets["training_ratings"].to_numpy() == train_counts[target_positions]).all()
        and (targets["test_ratings"].to_numpy() == test_counts[target_positions]).all(), "target file rating counts do not match the split")
require((targets["activity_group"].to_numpy() == group_label[target_positions]).all(),
        "a target user's Low/Medium/High activity group does not match the group of its training-rating count")
require((targets["activity_group"].value_counts() == 10).all() and targets["activity_group"].nunique() == 3,
        "target users must be 10 low-, 10 medium- and 10 high-activity users")
display(targets)

R_t, B_t = R_train[target_positions], B_train[target_positions]
R_squared = R_train.multiply(R_train).tocsr()
co_rated = (B_t @ B_train.T).toarray()
dot = (R_t @ R_train.T).toarray()
norm_t = (R_squared[target_positions] @ B_train.T).toarray()
norm_n = (B_t @ R_squared.T).toarray()
rating_sum_t = (R_t @ B_train.T).toarray()
rating_sum_n = (B_t @ R_train.T).toarray()
rating_min = 0
for level in range(1, 6):
    at_least = R_train.copy()
    at_least.data = (at_least.data >= level).astype(float)
    at_least.eliminate_zeros()
    rating_min = rating_min + (at_least[target_positions] @ at_least.T).toarray()
abs_diff = rating_sum_t + rating_sum_n - 2 * rating_min

co_rated[np.arange(30), target_positions] = 0
rows, cols = np.nonzero(co_rated > 0)
co = co_rated[rows, cols]
denominator = np.sqrt(norm_t[rows, cols] * norm_n[rows, cols])
cosine = np.divide(dot[rows, cols], denominator, out=np.full(len(co), np.nan), where=denominator > 0)
rated = np.asarray(B_train.sum(axis=1)).ravel()
n_t, n_n = rated[target_positions[rows]], rated[cols]
pairs = pd.DataFrame({
    "target_user": user_ids[target_positions[rows]], "neighbor_user": user_ids[cols], "co_rated": co.astype(int),
    "cosine": cosine, "jaccard": co / (n_t + n_n - co), "mean_abs_diff": abs_diff[rows, cols] / co,
    "target_rated": n_t.astype(int), "neighbor_rated": n_n.astype(int),
})
pairs.to_csv(PART2_DIR / "all_pairs.csv", index=False)
say()
say("EQUATIONS")
say("Raw cosine over the co-rated items P = I_u and I_v:  cos(u,v) = sum_p(r_up * r_vp) / ( sqrt(sum_p r_up^2) * sqrt(sum_p r_vp^2) ),  p in P.")
say("It uses co-rated items only and raw ratings (no mean-centering). It is defined only when |P| >= 1 and both square roots are > 0; otherwise it is")
say(f"undefined (NaN), counted, reported and excluded - never set to 0. Undefined cosine values found: {pairs['cosine'].isna().sum()} of {len(pairs):,} pairs.")
say("Jaccard on the complete training rated-item sets:  J(u,v) = |I_u and I_v| / |I_u or I_v| = |P| / (|I_u| + |I_v| - |P|).")
say("Implementation: the sums in these equations are computed with sparse matrix products (scipy.sparse is used only for storage and matrix multiplication); no library similarity function is used.")
say("For integer ratings |a - b| = a + b - 2*min(a,b) and min(a,b) = sum over k = 1..5 of [a >= k][b >= k], which gives the agreement sums on the co-rated items without a pair loop.")
say("Rating agreement on common items:  mean over p in P of |r_up - r_vp|.  Missing ratings are never treated as zero: every sum runs over observed ratings only.")
pairs = pairs.dropna(subset=["cosine"])
low = pairs["co_rated"].between(LOW_MIN, LOW_MAX)
high = pairs["co_rated"] >= HIGH_MIN

say()
say("TASK 1 - Co-rated items between each target user and every eligible candidate neighbor")
say("(eligible candidate = any other user with at least one co-rated training item)")
per_target = pairs.groupby("target_user")["co_rated"].agg(["size", "mean", "median", "max"])
per_target.columns = ["eligible_candidates", "mean_co_rated", "median_co_rated", "max_co_rated"]
per_target = targets.set_index("user_id")[["activity_group", "training_ratings"]].join(per_target)
per_target["eligible_candidates"] = per_target["eligible_candidates"].fillna(0).astype(int)
say(f"All 30 target users are listed; target users with no eligible candidate: {(per_target['eligible_candidates'] == 0).sum()} (statistics left as NaN).")
save(per_target, "task1_co_rating_per_target.csv")
overall = pd.Series({
    "pairs": len(pairs), "mean co-rated": pairs["co_rated"].mean(), "median co-rated": pairs["co_rated"].median(),
    "max co-rated": pairs["co_rated"].max(), "% pairs with 1 co-rated item": (pairs["co_rated"] == 1).mean() * 100,
    f"% pairs with {LOW_MIN}-{LOW_MAX} co-rated items": low.mean() * 100, f"% pairs with {HIGH_MIN}+ co-rated items": high.mean() * 100,
})
say("Overall:")
display(overall.round(2))
say(f"Thresholds (implementation choices): small overlap = {LOW_MIN}-{LOW_MAX} co-rated items, large overlap = {HIGH_MIN}+ (the maximum overlap is {pairs['co_rated'].max()}, "
    f"so 30 is not reachable for these users), high cosine >= {HIGH_COSINE}, high Jaccard >= {HIGH_JACCARD}.")

say()
say("TASK 2 - Pairs with small overlap but high raw cosine similarity")
say(f"(with 1 co-rated item the cosine of positive ratings is always 1, so those pairs are excluded)")
low_pool = pairs[low & (pairs["cosine"] >= HIGH_COSINE)]
say(f"Pairs meeting the definition: {len(low_pool):,}; the five with the highest cosine and fewest co-rated items (distinct targets) are:")
low_pairs = pick(low_pool, ["cosine", "co_rated"], [False, True])
save(low_pairs, "task2_low_overlap_high_cosine.csv")

say()
say("TASK 3 - Pairs with substantially larger overlap")
high_pairs = pick(pairs[high], ["co_rated"], [False])
save(high_pairs, "task3_high_overlap.csv")
comparison = pd.DataFrame({
    "pairs": [low.sum(), high.sum()],
    "mean_cosine": [pairs.loc[low, "cosine"].mean(), pairs.loc[high, "cosine"].mean()],
    "median_cosine": [pairs.loc[low, "cosine"].median(), pairs.loc[high, "cosine"].median()],
    "share_cosine_>=_0.95_%": [(pairs.loc[low, "cosine"] >= HIGH_COSINE).mean() * 100, (pairs.loc[high, "cosine"] >= HIGH_COSINE).mean() * 100],
}, index=["low overlap", "high overlap"])
say("All low-overlap pairs versus all high-overlap pairs:")
save(comparison, "task3_low_vs_high_comparison.csv")
m_low, m_high = comparison["mean_cosine"]
s_low, s_high = comparison["share_cosine_>=_0.95_%"]
same_mean = round(m_low, 2) == round(m_high, 2)
if low.sum() == 0 or high.sum() == 0:
    say("Interpretation: the comparison is not possible because at least one overlap group contains no pairs.")
else:
  say(f"Interpretation: the selected low-overlap pairs have cosine {low_pairs['cosine'].min():.2f}-{low_pairs['cosine'].max():.2f}, the selected high-overlap pairs "
    f"{high_pairs['cosine'].min():.2f}-{high_pairs['cosine'].max():.2f}. Over all pairs, low-overlap pairs have {'about the same' if same_mean else 'a higher' if m_low > m_high else 'a lower'} mean cosine "
    f"({m_low:.2f}) as high-overlap pairs ({m_high:.2f}), and {s_low:.2f}% of them reach cosine >= {HIGH_COSINE} versus {s_high:.2f}% of the high-overlap pairs. "
    + ("A cosine obtained from a few common items is at least as often high as one obtained from many, so its size alone is weak evidence of similarity."
       if s_low >= s_high else "High cosine is more frequent when the overlap is larger, but low-overlap pairs also reach it, so the overlap must be reported next to the cosine."))

say()
say("TASK 4 - Jaccard similarity of the selected pairs (complete rated-item sets)")
jaccard_table = pd.concat([low_pairs.assign(group="low overlap"), high_pairs.assign(group="high overlap")], ignore_index=True)
jaccard_table["union_size"] = jaccard_table["target_rated"] + jaccard_table["neighbor_rated"] - jaccard_table["co_rated"]
save(jaccard_table[["group", "target_user", "neighbor_user", "co_rated", "target_rated", "neighbor_rated", "union_size", "jaccard", "cosine"]],
     "task4_jaccard_selected_pairs.csv", 4)
jaccard_mean = jaccard_table.groupby("group")["jaccard"].mean()
say(f"Interpretation: the selected low-overlap pairs have mean Jaccard {jaccard_mean.get('low overlap', np.nan):.4f} and the high-overlap pairs {jaccard_mean.get('high overlap', np.nan):.4f}. "
    "Jaccard measures how much of the complete rating histories is shared, so it shows how little of the users' behaviour the cosine is based on.")

say()
say("TASK 5 - Scatter plot of raw cosine similarity versus number of co-rated items")
overlap_masks = {"low": pairs["co_rated"] <= LOW_MAX, "intermediate": pairs["co_rated"].between(LOW_MAX + 1, HIGH_MIN - 1), "high": high}
plt.figure(figsize=(9, 5.5))
for (name, mask), color, label in zip(overlap_masks.items(), ["tab:red", "gray", "tab:blue"],
                                      [f"low overlap (1-{LOW_MAX})", f"intermediate overlap ({LOW_MAX + 1}-{HIGH_MIN - 1})", f"high overlap ({HIGH_MIN}+)"]):
    plt.scatter(pairs.loc[mask, "co_rated"], pairs.loc[mask, "cosine"], s=4, alpha=0.3, color=color, label=label, rasterized=True)
plt.xscale("log")
plt.xlabel("Number of co-rated items (log scale)")
plt.ylabel("Raw cosine similarity")
plt.title("Raw cosine similarity vs. number of co-rated items")
plt.legend(markerscale=4)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "section1_part2_cosine_vs_co_rated.png", dpi=150)
plt.close()
say(f"Figure saved to {FIGURE_DIR / 'section1_part2_cosine_vs_co_rated.png'}")
overlap_groups = pd.DataFrame({
    "pairs": [m.sum() for m in overlap_masks.values()],
    "share_cosine_>=_0.95_%": [(pairs.loc[m, "cosine"] >= HIGH_COSINE).mean() * 100 if m.any() else np.nan for m in overlap_masks.values()],
    "min_cosine": [pairs.loc[m, "cosine"].min() if m.any() else np.nan for m in overlap_masks.values()],
    "max_cosine": [pairs.loc[m, "cosine"].max() if m.any() else np.nan for m in overlap_masks.values()],
}, index=list(overlap_masks))
save(overlap_groups, "task5_cosine_by_overlap_group.csv")
r_overlap = pairs["co_rated"].corr(pairs["cosine"])
share = overlap_groups["share_cosine_>=_0.95_%"]
if overlap_groups["pairs"]["low"] == 0 or overlap_groups["pairs"]["high"] == 0:
    say("Interpretation: the low- and high-overlap groups cannot be compared because one of them contains no pairs.")
else:
    say(f"Interpretation: the share of pairs with cosine >= {HIGH_COSINE} is {share['low']:.2f}% for low overlap (1-{LOW_MAX} co-rated items), "
        f"{share['intermediate']:.2f}% for intermediate overlap and {share['high']:.2f}% for high overlap ({HIGH_MIN}+); the cosine range is "
        f"{overlap_groups['min_cosine']['low']:.2f}-{overlap_groups['max_cosine']['low']:.2f} for low overlap and {overlap_groups['min_cosine']['high']:.2f}-{overlap_groups['max_cosine']['high']:.2f} for high overlap. "
        f"The correlation between co-rated items and cosine is r = {r_overlap:.2f}. "
        + (f"Cosine >= {HIGH_COSINE} is more frequent among low-overlap pairs than among high-overlap pairs, so very high values come disproportionately from pairs with few common items."
           if share['low'] > share['high'] else
           f"Cosine >= {HIGH_COSINE} is not more frequent among low-overlap pairs than among high-overlap pairs, so in this data a high cosine is not specific to small overlap, "
           "although low-overlap pairs still reach it with very little evidence."))

say()
say("TASK 6 - Do high cosine similarity and high Jaccard similarity occur together?")
say(f"(high cosine >= {HIGH_COSINE}, high Jaccard >= {HIGH_JACCARD}; pairs with 2 or more co-rated items)")
usable = pairs[pairs["co_rated"] >= 2]
high_cos, high_jac = usable["cosine"] >= HIGH_COSINE, usable["jaccard"] >= HIGH_JACCARD
contingency = pd.crosstab(np.where(high_cos, "high cosine", "low cosine"), np.where(high_jac, "high Jaccard", "low Jaccard"))
save(contingency, "task6_cosine_vs_jaccard.csv", 0)
share_low_jaccard = (~high_jac[high_cos]).mean() * 100
share_high_cos_among_high_jac = high_cos[high_jac].mean() * 100
pearson, spearman = usable["cosine"].corr(usable["jaccard"]), usable["cosine"].corr(usable["jaccard"], method="spearman")
say(f"Share of high-cosine pairs with low Jaccard: {share_low_jaccard:.2f}%; share of high-Jaccard pairs with high cosine: {share_high_cos_among_high_jac:.2f}%")
say(f"Correlation between cosine and Jaccard - Pearson: {pearson:.2f}, Spearman: {spearman:.2f}")
say(f"Interpretation: {share_low_jaccard:.2f}% of the high-cosine pairs have a Jaccard below {HIGH_JACCARD}, and the correlation is {'weak' if abs(spearman) < 0.3 else 'not weak'} (Spearman {spearman:.2f}). "
    + ("High cosine therefore does not necessarily occur together with high Jaccard: cosine uses only the co-rated items, Jaccard compares them with the complete rating histories."
       if share_low_jaccard > 50 else "In this data high cosine mostly occurs together with high Jaccard, but the two are still different measures and can disagree."))

say()
say("TASK 7 - High agreement on common items but low overlap relative to the complete rating histories")
say(f"(mean absolute rating difference on common items <= {HIGH_AGREEMENT}, Jaccard <= {LOW_JACCARD}, at least 3 co-rated items)")
agreement_pool = pairs[(pairs["co_rated"] >= 3) & (pairs["mean_abs_diff"] <= HIGH_AGREEMENT) & (pairs["jaccard"] <= LOW_JACCARD)]
say(f"Pairs meeting the definition: {len(agreement_pool):,} of {(pairs['co_rated'] >= 3).sum():,} pairs with 3 or more co-rated items; the best 10 (distinct targets first) are shown:")
cases = pick(agreement_pool, ["mean_abs_diff", "co_rated"], [True, False], 10)
cases["share_of_smaller_history_%"] = cases["co_rated"] / cases[["target_rated", "neighbor_rated"]].min(axis=1) * 100
save(cases, "task7_high_agreement_low_overlap.csv", 4)
if len(cases):
    say(f"Interpretation: in these pairs the users rate the common books almost identically, yet the common books are only {cases['share_of_smaller_history_%'].min():.2f}%-{cases['share_of_smaller_history_%'].max():.2f}% "
        f"of the smaller rating history (Jaccard {cases['jaccard'].min():.4f}-{cases['jaccard'].max():.4f}). Agreement on a few books says little about the rest of their tastes.")
else:
    say("Interpretation: no pair satisfies the definition, so no such case is reported.")

say()
say("FIVE DOCUMENTED COUNTEREXAMPLES - ratings on the co-rated items of the Task 2 pairs (low overlap, high cosine)")
if len(low_pairs) < 5:
    say(f"Only {len(low_pairs)} counterexamples can be documented because only {len(low_pairs)} pairs satisfy the Task 2 definition.")
counterexamples = []
for number, row in low_pairs.iterrows():
    t_row = R_train.getrow(np.searchsorted(user_ids, row["target_user"]))
    n_row = R_train.getrow(np.searchsorted(user_ids, row["neighbor_user"]))
    t_ratings, n_ratings = dict(zip(t_row.indices, t_row.data)), dict(zip(n_row.indices, n_row.data))
    shared = sorted(set(t_ratings) & set(n_ratings))
    t_values, n_values = [t_ratings[k] for k in shared], [n_ratings[k] for k in shared]
    require(len(shared) == row["co_rated"] and abs(cosine_of(t_values, n_values) - row["cosine"]) < 1e-9, "counterexample does not match the calculated pair values")
    ratio = np.array(n_values) / np.array(t_values)
    proportional = np.allclose(ratio, ratio[0])
    share = len(shared) / min(row["target_rated"], row["neighbor_rated"]) * 100
    mad = np.abs(np.array(t_values) - np.array(n_values)).mean()
    interpretation = (f"cosine {row['cosine']:.2f} rests on only {len(shared)} common books ({share:.2f}% of the smaller history) and Jaccard is {row['jaccard']:.4f}; "
                      + ("the ratings on the common books are proportional, which forces a cosine near 1 whatever the size of the histories."
                         if proportional else f"the ratings are not identical (mean absolute difference {mad:.2f}) but all positive, so raw cosine stays high.")
                      + " Too little evidence to trust this similarity.")
    counterexamples.append({"target_user": row["target_user"], "neighbor_user": row["neighbor_user"], "books": [int(item_ids[k]) for k in shared],
                            "target_ratings": t_values, "neighbor_ratings": n_values, "cosine": row["cosine"], "jaccard": row["jaccard"],
                            "target_rated": row["target_rated"], "neighbor_rated": row["neighbor_rated"], "interpretation": interpretation})
    say(f"{number + 1}. users {row['target_user']} and {row['neighbor_user']}: books {counterexamples[-1]['books']}, target ratings {t_values}, "
        f"neighbor ratings {n_values} ({row['target_rated']} and {row['neighbor_rated']} rated books)")
    say("   Interpretation:", interpretation)
pd.DataFrame(counterexamples).to_csv(PART2_DIR / "five_counterexamples.csv", index=False)

say()
say("Q1.4 - Can two users have a cosine similarity of 1.0 and a very low Jaccard similarity?")
say("Yes. cos(u,v) = sum_p r_up r_vp / (sqrt(sum_p r_up^2) sqrt(sum_p r_vp^2)) over the co-rated items P, and it equals 1 whenever the ratings on P are proportional.")
say("J(u,v) = |P| / (|I_u| + |I_v| - |P|) also depends on the items rated outside P.")
say(f"Example: user A rated 1000 books, user B rated 2 of them, and both gave (4, 5): cosine = (16 + 25) / (sqrt(41) * sqrt(41)) = {cosine_of([4, 5], [4, 5]):.2f}, Jaccard = 2 / (1000 + 2 - 2) = {2 / 1000:.4f}.")
say("As |I_u| grows, J tends to 0 while the cosine stays 1.")
say(f"In the data: {(usable['cosine'] >= 0.9999).sum():,} pairs have cosine 1.00 and their lowest Jaccard is {usable.loc[usable['cosine'] >= 0.9999, 'jaccard'].min():.4f}.")

say()
say("Q1.5 - User A shares 3 ratings with the target user and User B shares 30. Should User B always be preferred?")
say("No. The number of co-rated items shows how reliable a similarity is, not how similar the users are.")
say("Significance weighting (lecture 8): DiscountedSim(u,v) = Sim(u,v) * DF, DF = min(|P|, beta) / beta.")
target_ratings = [5, 1] * 15
cos_a, cos_b = cosine_of(target_ratings[:3], target_ratings[:3]), cosine_of(target_ratings, [1, 5] * 15)
beta = 5
say(f"Hypothetical example: A has the same 3 ratings as the target (cosine = {cos_a:.2f}); B has 30 co-rated items but the opposite rating pattern (cosine = {cos_b:.2f}).")
say(f"With beta = {beta}: DF(A) = {3 / beta:.2f}, DF(B) = {min(30, beta) / beta:.2f}, DiscountedSim(A) = {cos_a * 3 / beta:.2f}, DiscountedSim(B) = {cos_b:.2f}.")
say("A is the better neighbor here. B is preferred only if its discounted similarity is higher, and a neighbor must also have rated the item being predicted.")

say()
say("Q1.6 - Does increasing the number of co-rated items necessarily increase cosine similarity?")
say("No. An extra co-rated item lowers the cosine when the two users disagree on it.")
say(f"Hypothetical counterexample: target (5, 4, 1), neighbor (5, 4, 5). On the first 2 items cosine = {cosine_of([5, 4], [5, 4]):.2f}; "
    f"on all 3 items cosine = (25 + 16 + 5) / (sqrt(42) * sqrt(66)) = {cosine_of([5, 4, 1], [5, 4, 5]):.2f}.")

say()
say("DIAGNOSTIC CONCLUSION - dataset characteristics most likely to affect subsequent experiments")
say(f"1. Sparse overlap: training density is {R_train.nnz / (m_all * n_all) * 100:.2f}%, the median number of co-rated items between a target user and a candidate is "
    f"{pairs['co_rated'].median():.0f}, {pairs['co_rated'].le(LOW_MAX).mean() * 100:.2f}% of pairs share {LOW_MAX} or fewer items and only {high.mean() * 100:.2f}% share {HIGH_MIN} or more.")
say(f"2. Inflated raw cosine: all ratings are positive and skewed towards 4 and 5, so the median cosine is {pairs['cosine'].median():.2f} and {len(low_pool):,} "
    f"low-overlap pairs reach {HIGH_COSINE} or more.")
say(f"3. Cosine and Jaccard disagree: {share_low_jaccard:.2f}% of the high-cosine pairs have Jaccard below {HIGH_JACCARD}.")
say(f"4. Uneven activity: target users have {targets['training_ratings'].min()} to {targets['training_ratings'].max()} training ratings, so low-activity users have far fewer usable neighbors.")
say("Consequence: neighbor selection should use a minimum number of co-rated items or a discount factor, and coverage must be reported next to MAE and RMSE.")
log_file.close()