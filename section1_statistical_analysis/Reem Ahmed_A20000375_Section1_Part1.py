
"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 1, Part 1: Rating distribution and user behavior

Student ID : A20000375
Full name  : Reem Ahmed
Track      : AIE

"""
import builtins
import itertools
import math
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / 'dataset' / 'ratings.csv').exists()), None)
if ROOT is None:
    raise SystemExit('ERROR: dataset/ratings.csv was not found in any parent folder of this script')
RANDOM_STATE = 425
OUT = ROOT / 'results' / 'section 1 results' / 'section1_part1'
FIG = ROOT / 'results' / 'section 1 results' / 'figures'
for folder in (OUT, FIG):
    folder.mkdir(parents=True, exist_ok=True)
log_file = open(OUT / 'results.txt', 'w', encoding='utf-8')

def say(*args):
    builtins.print(*args)
    builtins.print(*args, file=log_file)

def display(obj):
    """notebook-style display replaced by a plain print that is also written to results.txt"""
    say(obj.to_string() if hasattr(obj, 'to_string') else obj)

def save_figure(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()
    say(f'Figure saved: {FIG / name}')
data_file = ROOT / 'dataset' / 'ratings.csv'
ratings = pd.read_csv(data_file)
say('Ratings loaded from:', data_file)
ratings.columns = ratings.columns.str.strip().str.lower()
needed = ['user_id', 'book_id', 'rating']
absent = [c for c in needed if c not in ratings.columns]
if absent:
    raise ValueError(f'Missing required columns: {absent}')
ratings = ratings[needed]
invalid = ~(ratings.notna().all(axis=1) & ratings['rating'].between(1, 5) & (ratings['rating'] % 1 == 0))
if invalid.any():
    say(f'Removed {int(invalid.sum()):,} invalid rows (missing value or rating that is not an integer from 1 to 5).')
ratings = ratings[~invalid]
ratings['user_id'] = ratings['user_id'].astype('int32')
ratings['book_id'] = ratings['book_id'].astype('int32')
ratings['rating'] = ratings['rating'].astype('float64')
dupes = int(ratings.duplicated(['user_id', 'book_id']).sum())
if dupes:
    say(f'Found {dupes:,} duplicate user-book rows, keeping the last one of each (conflict rule: the latest record wins).')
    ratings = ratings.drop_duplicates(['user_id', 'book_id'], keep='last')
else:
    say('No duplicate user-book rows and no invalid ratings were found.')
ratings = ratings.reset_index(drop=True)
books = None
if (ROOT / 'dataset' / 'books.csv').exists():
    books = pd.read_csv(ROOT / 'dataset' / 'books.csv', usecols=['book_id', 'title', 'authors']).set_index('book_id')
    say('Book titles loaded from the local books.csv')
else:
    say('No dataset/books.csv found, book ids are shown instead of titles.')

def book_label(book_id, max_len=60):
    if books is not None and book_id in books.index:
        title = str(books.loc[book_id, 'title'])
        return title if len(title) <= max_len else title[:max_len - 3] + '...'
    return f'book {book_id}'
say(f'Rows (observed ratings): {len(ratings):,}')
say(f"Unique users: {ratings['user_id'].nunique():,}")
say(f"Unique books: {ratings['book_id'].nunique():,}")
display(ratings.head())
user_stats = ratings.groupby('user_id')['rating'].agg(ratings_count='count', average_rating='mean')
item_stats = ratings.groupby('book_id')['rating'].agg(ratings_count='count', average_rating='mean')
global_rating_distribution = ratings['rating'].value_counts().sort_index().rename_axis('rating').to_frame('count')
global_rating_distribution['percentage'] = global_rating_distribution['count'] / len(ratings) * 100
say('Per-user statistics (first rows):')
display(user_stats.head())
say('Per-book statistics (first rows):')
display(item_stats.head())
say('Summary of ratings per user and per book:')
display(pd.DataFrame({'ratings per user': user_stats['ratings_count'].describe(), 'ratings per book': item_stats['ratings_count'].describe()}))
say('Global rating distribution:')
display(global_rating_distribution)
say(f"Global average rating: {ratings['rating'].mean():.4f}")
user_stats.to_csv(OUT / 'user_statistics.csv')
item_stats.to_csv(OUT / 'book_statistics.csv')
global_rating_distribution.to_csv(OUT / 'global_rating_distribution.csv')
say('Saved the three tables to', OUT)
m = ratings['user_id'].nunique()
n = ratings['book_id'].nunique()
N_r = len(ratings)
possible_ratings = m * n
density = N_r / possible_ratings * 100
sparsity = (1 - N_r / possible_ratings) * 100
say(f'm (users)                 = {m:,}')
say(f'n (books)                 = {n:,}')
say(f'N_r (observed ratings)    = {N_r:,}')
say(f'Possible ratings (m x n)  = {possible_ratings:,}')
say(f'Density                   = {density:.6f}%')
say(f'Sparsity                  = {sparsity:.6f}%')
say(f'Density + Sparsity        = {density + sparsity:.6f}%')
missing_entries = possible_ratings - N_r
missing_pct = missing_entries / possible_ratings * 100
if missing_entries <= 0:
    raise ValueError('The rating matrix has no missing entries - dataset does not meet the requirement.')
say(f'Missing (unrated) user-book cells: {missing_entries:,} ({missing_pct:.4f}% of the matrix)')
say(f'Observed + missing = {N_r + missing_entries:,}  ->  equals m x n: {N_r + missing_entries == possible_ratings}')
books_per_user = ratings.groupby('user_id').size()
users_per_book = ratings.groupby('book_id').size()
say(f'Most books rated by a single user: {books_per_user.max():,} of {n:,} ({books_per_user.max() / n * 100:.2f}%)')
say(f'Most users who rated a single book: {users_per_book.max():,} of {m:,} ({users_per_book.max() / m * 100:.2f}%)')
say(f'Users with at least one missing entry: {(books_per_user < n).sum():,} of {m:,}')
say(f'Books with at least one missing entry: {(users_per_book < m).sum():,} of {n:,}')
rating_scale_ok = pd.api.types.is_numeric_dtype(ratings['rating']) and ratings['rating'].between(1, 5).all()
criteria = pd.DataFrame({'Property': ['Users', 'Items', 'Observed ratings', 'Rating scale', 'Rating matrix'], 'Minimum requirement': ['1,000', '500', '100,000', 'Numerical, convertible to 1-5', 'Must contain missing entries'], 'This dataset': [f'{m:,}', f'{n:,}', f'{N_r:,}', f"numerical, {ratings['rating'].min():.0f}-{ratings['rating'].max():.0f}", f'{missing_entries:,} missing entries ({missing_pct:.2f}%)'], 'Satisfied': ['Yes' if m >= 1000 else 'No', 'Yes' if n >= 500 else 'No', 'Yes' if N_r >= 100000 else 'No', 'Yes' if rating_scale_ok else 'No', 'Yes' if missing_entries > 0 else 'No']})
display(criteria)
if not (criteria['Satisfied'] == 'Yes').all():
    raise ValueError('At least one dataset selection criterion is not satisfied.')
say('All dataset selection criteria are satisfied.')
rating_counts = ratings['rating'].value_counts().sort_index()
rating_percentages = rating_counts / len(ratings) * 100
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(rating_counts.index.astype(int).astype(str), rating_counts.values)
for bar, pct in zip(bars, rating_percentages):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{pct:.1f}%', ha='center', va='bottom')
ax.set_xlabel('Rating')
ax.set_ylabel('Number of observed ratings')
ax.yaxis.set_major_formatter(lambda value, pos: f'{value / 1000000.0:.2f}M')
ax.set_title('Global Rating Frequency Distribution - Goodbooks-10k')
save_figure('global_rating_distribution.png')
display(pd.DataFrame({'count': rating_counts, 'percentage': rating_percentages}))
counts = rating_counts.to_numpy()
mode_rating = int(rating_counts.idxmax())
skewness = ratings['rating'].skew()
share_4_5 = rating_percentages.loc[[4.0, 5.0]].sum()
share_1_2 = rating_percentages.loc[[1.0, 2.0]].sum()
u_shaped = counts[0] > counts[1:-1].min() and counts[-1] > counts[1:-1].min()
j_shaped = bool(np.all(np.diff(counts) > 0))
reverse_j = bool(np.all(np.diff(counts) < 0))
say(f'Most common rating: {mode_rating}')
say(f'Ratings of 4 or 5: {share_4_5:.2f}%   |   ratings of 1 or 2: {share_1_2:.2f}%')
say(f'Skewness of the ratings: {skewness:.3f}')
if u_shaped:
    verdict = 'U-shaped: the extreme ratings are used much more than the middle ones.'
elif j_shaped:
    verdict = 'J-shaped: frequency keeps rising and peaks at the highest rating.'
elif reverse_j:
    verdict = 'Reverse-J: frequency keeps falling from the lowest rating.'
elif skewness < 0:
    verdict = f'Neither U- nor J-shaped: a single peak at {mode_rating} with a long tail towards low ratings (negatively / left skewed).'
else:
    verdict = f'Neither U- nor J-shaped: a single peak at {mode_rating}, skewed towards high ratings.'
say('Verdict:', verdict)
say(f'Interpretation: the distribution is not J-shaped (the count does not keep rising to 5) and not U-shaped; {share_4_5:.1f}% of the ratings are 4 or 5, so most users rate positively and a high rating alone says little about a book - this is the positivity bias that later inflates raw cosine similarity.')
top_n = max(1, math.ceil(0.1 * len(item_stats)))
top_books = item_stats.sort_values('ratings_count', ascending=False).head(top_n).copy()
top_books_rating_count = int(top_books['ratings_count'].sum())
top_books_share = top_books_rating_count / N_r * 100
say(f'Books in the top 10%: {top_n:,} of {n:,}')
say(f'Ratings received by those books: {top_books_rating_count:,} of {N_r:,}')
say(f'Share of all observed ratings: {top_books_share:.2f}%')
say(f'Share left for the other 90% of books: {100 - top_books_share:.2f}%')
preview = top_books.head(10).copy()
preview.insert(0, 'title', [book_label(b) for b in preview.index])
display(preview)
top_books.assign(title=[book_label(b) for b in top_books.index]).to_csv(OUT / 'top_10_percent_most_rated_books.csv')

def classify_rater(avg):
    if avg < 3.0:
        return 'Strict'
    if avg <= 4.0:
        return 'Moderate'
    return 'Generous'
order = ['Strict', 'Moderate', 'Generous']
user_stats['rater_category'] = user_stats['average_rating'].map(classify_rater)
category_counts = user_stats['rater_category'].value_counts().reindex(order, fill_value=0)
display(pd.DataFrame({'users': category_counts, 'percentage_of_users': category_counts / len(user_stats) * 100}))
say(f"Average of all user averages: {user_stats['average_rating'].mean():.3f}")
user_stats.to_csv(OUT / 'user_statistics_with_categories.csv')
category_activity = user_stats.groupby('rater_category').agg(number_of_users=('ratings_count', 'size'), average_ratings_per_user=('ratings_count', 'mean'), median_ratings_per_user=('ratings_count', 'median'), total_ratings=('ratings_count', 'sum'), mean_user_rating=('average_rating', 'mean')).reindex(order)
category_activity['user_percentage'] = category_activity['number_of_users'] / len(user_stats) * 100
category_activity['share_of_all_ratings'] = category_activity['total_ratings'] / N_r * 100
display(category_activity)
category_activity.to_csv(OUT / 'rater_category_activity.csv')
x = user_stats['ratings_count'].astype(float)
y = user_stats['average_rating'].astype(float)
pearson_corr = x.corr(y, method='pearson')
spearman_corr = x.corr(y, method='spearman')
slope, intercept = np.polyfit(np.log10(x), y, 1)
line_x = np.linspace(x.min(), x.max(), 200)
plt.figure(figsize=(8, 5))
plt.scatter(x, y, alpha=0.15, s=8)
plt.plot(line_x, intercept + slope * np.log10(line_x), color='red', linewidth=2, label='linear trend on log10(ratings)')
plt.xscale('log')
plt.xlabel('Number of ratings per user (log scale)')
plt.ylabel('Average rating per user')
plt.title('User Rating Activity vs. Average Rating')
plt.legend()
save_figure('user_activity_vs_average_rating.png')
say(f'Ratings per user range from {int(x.min())} to {int(x.max())}')
say(f'Pearson correlation:  {pearson_corr:.4f}')
say(f'Spearman correlation: {spearman_corr:.4f}')
say(f'Trend line: average rating changes by {slope:.3f} for every 10x increase in ratings')
say(f'Variance of average rating explained by activity (r squared): {pearson_corr ** 2 * 100:.2f}%')
activity_groups = pd.qcut(user_stats['ratings_count'], 5, duplicates='drop')
by_activity = user_stats.groupby(activity_groups, observed=True).agg(users=('ratings_count', 'size'), fewest_ratings=('ratings_count', 'min'), most_ratings=('ratings_count', 'max'), mean_of_user_averages=('average_rating', 'mean'))
say('Average rating by activity group (least active -> most active):')
display(by_activity)
strength = 'very weak' if abs(pearson_corr) < 0.1 else 'weak' if abs(pearson_corr) < 0.3 else 'moderate or strong'
direction = 'negative' if pearson_corr < 0 else 'positive'
say(f'Reading: a {strength} {direction} relationship.')
say('Interpretation: ' + ('activity explains almost nothing about how high a user rates, so heavy and light raters can be compared without a strong activity bias.' if abs(pearson_corr) < 0.1 else 'activity and average rating are related, so heavy and light raters rate differently.'))
min_history = 50
mean_window = 0.01
max_overlap = 0.05
star_share = ratings.groupby(['user_id', 'rating']).size().unstack(fill_value=0)
star_share = star_share.div(star_share.sum(axis=1), axis=0)
star_share.columns = [f'share_{int(c)}' for c in star_share.columns]
star_cols = list(star_share.columns)
user_features = user_stats.join(star_share)
user_features['rating_std'] = ratings.groupby('user_id')['rating'].std()
by_user = ratings.sort_values(['user_id', 'book_id']).reset_index(drop=True)
starts = np.concatenate([[0], user_stats['ratings_count'].cumsum().to_numpy()])
position = {uid: i for i, uid in enumerate(user_stats.index)}
sorted_books = by_user['book_id'].to_numpy()
sorted_ratings = by_user['rating'].to_numpy()
history_cache = {}

def rated_books(uid):
    if uid not in history_cache:
        i = position[uid]
        history_cache[uid] = set(sorted_books[starts[i]:starts[i + 1]].tolist())
    return history_cache[uid]
eligible = user_features[user_features['ratings_count'] >= min_history]
say(f'Users with at least {min_history} ratings: {len(eligible):,} of {len(user_features):,}')
rng = np.random.default_rng(RANDOM_STATE)
mean_of = eligible['average_rating'].to_dict()
shares_of = dict(zip(eligible.index, eligible[star_cols].to_numpy()))
low, high = eligible['average_rating'].quantile([0.01, 0.99])
centers = np.arange(round(low, 2), round(high, 2), 0.01)
best = None
windows_used = 0
trios_checked = 0
for center in centers:
    in_window = eligible[(eligible['average_rating'] - center).abs() <= mean_window / 2]
    if len(in_window) < 30:
        continue
    windows_used += 1
    by_std = in_window.sort_values('rating_std', kind='mergesort')
    random_pick = rng.choice(in_window.index.to_numpy(), size=8, replace=False)
    pool = list(dict.fromkeys(list(by_std.index[:8]) + list(by_std.index[-8:]) + list(random_pick)))
    pair_info = {}
    for a, b in itertools.combinations(pool, 2):
        A, B = (rated_books(a), rated_books(b))
        jaccard = len(A & B) / len(A | B)
        distance = 0.5 * np.abs(shares_of[a] - shares_of[b]).sum()
        pair_info[a, b] = (jaccard, distance)
    for trio in itertools.combinations(pool, 3):
        pairs = list(itertools.combinations(trio, 2))
        trios_checked += 1
        worst_overlap = max((pair_info[p][0] for p in pairs))
        if worst_overlap > max_overlap:
            continue
        smallest_difference = min((pair_info[p][1] for p in pairs))
        if best is None or smallest_difference > best['difference']:
            means = [mean_of[u] for u in trio]
            best = {'users': [int(u) for u in trio], 'difference': smallest_difference, 'overlap': worst_overlap, 'mean_spread': max(means) - min(means)}
if best is None:
    raise ValueError('No trio found - try a larger max_overlap or a smaller min_history.')
say(f'Windows searched: {windows_used}, trios checked: {trios_checked:,}')
say(f"Selected users: {best['users']}")
say(f"Spread of their averages: {best['mean_spread']:.4f}")
say(f"Largest pairwise Jaccard overlap of rated books: {best['overlap']:.4f}")
say(f"Smallest pairwise distance between rating distributions: {best['difference']:.3f}")
trio = best['users']
summary = user_features.loc[trio, ['ratings_count', 'average_rating', 'rating_std'] + star_cols].copy()
summary[star_cols] = summary[star_cols] * 100
summary = summary.rename(columns={c: f'pct_{c[-1]}_star' for c in star_cols}).round(3)
say('The three selected users:')
display(summary)
pair_rows = []
for a, b in itertools.combinations(trio, 2):
    A, B = (rated_books(a), rated_books(b))
    shared = A & B
    ia, ib = (position[a], position[b])
    rating_a = dict(zip(sorted_books[starts[ia]:starts[ia + 1]], sorted_ratings[starts[ia]:starts[ia + 1]]))
    rating_b = dict(zip(sorted_books[starts[ib]:starts[ib + 1]], sorted_ratings[starts[ib]:starts[ib + 1]]))
    avg_gap = np.mean([abs(rating_a[k] - rating_b[k]) for k in shared]) if shared else np.nan
    pair_rows.append({'user_a': a, 'user_b': b, 'books_rated_by_both': len(shared), 'jaccard_overlap': round(len(shared) / len(A | B), 4), 'avg_rating_gap_on_shared_books': round(avg_gap, 3) if shared else np.nan, 'distribution_distance': round(0.5 * np.abs(shares_of[a] - shares_of[b]).sum(), 3)})
say('Pairwise comparison:')
display(pd.DataFrame(pair_rows))
fig, ax = plt.subplots(figsize=(8, 4.5))
width = 0.26
stars = np.arange(1, 6)
for i, uid in enumerate(trio):
    label = f"user {uid} (avg {user_features.loc[uid, 'average_rating']:.3f})"
    ax.bar(stars + (i - 1) * width, user_features.loc[uid, star_cols].to_numpy() * 100, width, label=label)
ax.set_xlabel('Rating')
ax.set_ylabel("Share of the user's ratings (%)")
ax.set_xticks(stars)
ax.set_title('Same average, different rating behaviour')
ax.legend()
save_figure('same_average_different_behaviour.png')
example_rows = []
for uid in trio:
    i = position[uid]
    history = by_user.iloc[starts[i]:starts[i + 1]]
    lowest = history.sort_values(['rating', 'book_id']).head(5)
    highest = history.sort_values(['rating', 'book_id'], ascending=[False, True]).head(5)
    for label, part in [('Lowest-rated', lowest), ('Highest-rated', highest)]:
        for _, row in part.iterrows():
            example_rows.append({'user_id': uid, 'side': label, 'rating': row['rating'], 'book_id': int(row['book_id']), 'title': book_label(int(row['book_id']))})
history_examples = pd.DataFrame(example_rows)
display(history_examples)
summary.to_csv(OUT / 'three_similar_average_users.csv')
history_examples.to_csv(OUT / 'three_users_rating_history_examples.csv', index=False)
book_mean = ratings.groupby('book_id')['rating'].transform('mean')
total_variance = ratings['rating'].var(ddof=0)
within_book_variance = ((ratings['rating'] - book_mean) ** 2).mean()
explained_by_book = (1 - within_book_variance / total_variance) * 100
popular_books = item_stats.index[item_stats['ratings_count'] >= 100]
within_book_std = ratings.groupby('book_id')['rating'].std().loc[popular_books]
say(f'Share of 4-5 star ratings in the whole dataset: {share_4_5:.2f}%')
say(f"Overall standard deviation of ratings: {ratings['rating'].std():.3f}")
say(f'Average standard deviation of ratings for the SAME book (books with 100+ ratings): {within_book_std.mean():.3f}')
say(f'Share of rating variance explained by knowing the book: {explained_by_book:.1f}%')
say(f'Share of rating variance still unexplained (users disagree about the same book): {100 - explained_by_book:.1f}%')
say()
say(f"User averages: mean {user_stats['average_rating'].mean():.3f}, std {user_stats['average_rating'].std():.3f}")
say(f"Middle 50% of users average between {user_stats['average_rating'].quantile(0.25):.2f} and {user_stats['average_rating'].quantile(0.75):.2f}")
say(f"Task 8 trio: averages differ by only {best['mean_spread']:.4f}, but they share at most {best['overlap'] * 100:.1f}% of their rated books")
say('Q1.1 answer: no. A distribution concentrated on high ratings only says that ratings are high on average; the share of rating variance explained by knowing the book is small and ratings of the same book still vary, so users with high ratings can still like different books.')
example = pd.DataFrame({'User A': [5, 5, 1, 1], 'User B': [1, 1, 5, 5]}, index=['Book 1', 'Book 2', 'Book 3', 'Book 4'])
display(example)
mean_a, mean_b = (example['User A'].mean(), example['User B'].mean())
centered_a, centered_b = (example['User A'] - mean_a, example['User B'] - mean_b)
pearson = (centered_a * centered_b).sum() / np.sqrt((centered_a ** 2).sum() * (centered_b ** 2).sum())
cosine_raw = (example['User A'] * example['User B']).sum() / np.sqrt((example['User A'] ** 2).sum() * (example['User B'] ** 2).sum())
say(f'Average rating  - User A: {mean_a:.1f}, User B: {mean_b:.1f}')
say(f'Pearson correlation on the same books: {pearson:.2f}')
say(f'Cosine similarity on raw ratings:      {cosine_raw:.2f}')
say('Q1.2 answer: yes. Both users average 3.0 and have identical rating counts, yet Pearson is -1.00 while the raw cosine is still positive: the average hides opposite preferences, so a collaborative filter that trusts averages or raw cosine would treat opposite users as similar.')
typical_std = within_book_std.mean()
say(f'Typical standard deviation of ratings for one book: {typical_std:.3f}')
say('Rough normal approximation, only meant as an illustration (it is very crude for 2 ratings):')
for label, n_users, avg in [('5.0 from 2 users', 2, 5.0), ('4.3 from 500 users', 500, 4.3)]:
    se = typical_std / math.sqrt(n_users)
    say(f'  {label}: standard error ~ {se:.2f}, rough 95% range {avg - 1.96 * se:.2f} to {min(5.0, avg + 1.96 * se):.2f}')
big_books = item_stats.index[item_stats['ratings_count'] >= 500]
big_ratings = ratings[ratings['book_id'].isin(big_books)]
full_average = item_stats.loc[big_books, 'average_rating']
sample_rng = np.random.default_rng(RANDOM_STATE)
say(f'Books with 500+ ratings: {len(big_books):,}')
say(f'Their real averages: mean {full_average.mean():.2f}, and only {(full_average >= 4.5).mean() * 100:.1f}% of them have a real average of 4.5 or more')
rows = []
for sample_size in [2, 10, 50, 200]:
    sample_avg = big_ratings.groupby('book_id')['rating'].apply(lambda s: sample_rng.choice(s.to_numpy(), size=sample_size, replace=False).mean())
    error = (sample_avg - full_average.loc[sample_avg.index]).abs()
    rows.append({'ratings used per book': sample_size, 'mean absolute error': round(error.mean(), 3), '% books averaging exactly 5.0': round((sample_avg == 5.0).mean() * 100, 2), '% books averaging 4.5 or more': round((sample_avg >= 4.5).mean() * 100, 2)})
display(pd.DataFrame(rows))
say()
say('Q1.3 answer: no. An average of 5.0 from two users has a large standard error and the sampling table above shows that averages based on 2 ratings are often exactly 5.0 or far from the true average, whereas 4.3 from 500 users is a stable estimate. Only the 500-user average can be trusted as a level; the 2-user product may still be better or worse - that cannot be concluded.')
say()
say('Diagnostic summary: ratings are positive-skewed, the matrix is extremely sparse, a few books collect a large share of all ratings and users with the same average can have very different histories; similarity measures therefore need centering and an overlap-based reliability weight in the next sections.')
log_file.close()
