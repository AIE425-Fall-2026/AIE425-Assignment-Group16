from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

SEED = 425
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.20
MIN_TRAIN, MIN_TEST = 20, 10
N_PER_GROUP = 10
GROUP_NAMES = ["Low", "Medium", "High"]
N_TARGETS = N_PER_GROUP * len(GROUP_NAMES)
ROLE_NAMES = np.array(["training", "validation", "test"], dtype=object)   # role code 0 / 1 / 2


def find_project_root(script_file):
    """First parent folder of the script that contains dataset/ratings.csv."""
    here = Path(script_file).resolve().parent
    root = next((p for p in [here, *here.parents] if (p / "dataset" / "ratings.csv").exists()), None)
    if root is None:
        raise SystemExit("ERROR: dataset/ratings.csv was not found in any parent folder of this script")
    return root


def clean_ratings(raw, sort=True):
    """Returns (clean data, number of invalid rows removed, number of duplicate user-book rows removed).
    Invalid = missing value, or rating that is not an integer in 1-5. Duplicates: the last record is kept.
    sort=True orders the rows by (user_id, book_id); sort=False keeps the file order."""
    bad = ~(raw[["user_id", "book_id", "rating"]].notna().all(axis=1) & raw["rating"].between(1, 5) & (raw["rating"] % 1 == 0))
    valid = raw[~bad]
    data = valid.drop_duplicates(["user_id", "book_id"], keep="last")
    if sort:
        data = data.sort_values(["user_id", "book_id"])
    return data.reset_index(drop=True), int(bad.sum()), len(valid) - len(data)


def encode_ids(data):
    """(user_codes, user_ids, item_codes, item_ids); ids are sorted so searchsorted(user_ids, id) gives the row."""
    user_codes, user_ids = pd.factorize(data["user_id"], sort=True)
    item_codes, item_ids = pd.factorize(data["book_id"], sort=True)
    return user_codes, user_ids, item_codes, item_ids


def split_sizes(total):
    """(test size, validation size) for `total` observed ratings."""
    n_test = round(TEST_FRACTION * total)
    return n_test, round(VALIDATION_FRACTION * (total - n_test))


def make_split(user_codes, item_codes, seed=SEED):
    """Role code per rating: 0 = training, 1 = validation, 2 = test (see the module docstring)."""
    total = len(user_codes)
    n_test, n_validation = split_sizes(total)
    rng = np.random.default_rng(seed)
    role = np.zeros(total, dtype=np.int8)
    user_left, item_left = np.bincount(user_codes).tolist(), np.bincount(item_codes).tolist()
    users, items = user_codes.tolist(), item_codes.tolist()
    for label, quota in ((2, n_test), (1, n_validation)):
        taken = 0
        for idx in rng.permutation(total).tolist():
            if taken == quota:
                break
            if role[idx] == 0 and user_left[users[idx]] > 1 and item_left[items[idx]] > 1:
                role[idx] = label
                user_left[users[idx]] -= 1
                item_left[items[idx]] -= 1
                taken += 1
        if taken != quota:
            raise ValueError("could not reserve the required share of ratings")
    return role


def check_split(role, user_codes, item_codes):
    """Verifies the sizes (20% test, 20% of the rest validation) and that test users/items are in training."""
    total = len(role)
    n_test, n_validation = split_sizes(total)
    train, validation, test = role == 0, role == 1, role == 2
    if test.sum() != n_test:
        raise ValueError(f"test set has {test.sum():,} ratings but exactly {n_test:,} (20% of {total:,}) are required")
    if validation.sum() != n_validation:
        raise ValueError(f"validation set has {validation.sum():,} ratings but exactly {n_validation:,} (20% of the remaining {total - n_test:,}) are required")
    if train.sum() != total - n_test - n_validation:
        raise ValueError("training set size is inconsistent")
    if not np.isin(user_codes[test], user_codes[train]).all():
        raise ValueError("a test user is missing from the training set")
    if not np.isin(item_codes[test], item_codes[train]).all():
        raise ValueError("a test item is missing from the training set")


def save_split(split_file, data, role):
    pd.DataFrame({"user_id": data["user_id"], "book_id": data["book_id"], "set": ROLE_NAMES[role]}).to_csv(split_file, index=False)


def split_from_labels(labels):
    """Role codes from the text labels of a saved split file."""
    codes = pd.Series(labels).map({name: k for k, name in enumerate(ROLE_NAMES)})
    if codes.isna().any():
        raise ValueError("saved split contains unknown set labels")
    return codes.to_numpy().astype(np.int8)


def read_saved_split(split_file, data):
    """Role codes of a saved split_assignments.csv after checking that it belongs to `data`."""
    saved = pd.read_csv(split_file)
    if not (len(saved) == len(data) and (saved["user_id"].to_numpy() == data["user_id"].to_numpy()).all()
            and (saved["book_id"].to_numpy() == data["book_id"].to_numpy()).all()):
        raise ValueError("saved split does not match the ratings data")
    return split_from_labels(saved["set"])


def build_rating_matrix(data, user_codes, item_codes, mask, shape):
    """Sparse CSR matrix R of the ratings selected by `mask` (observed entries only) and its 0/1 matrix B."""
    R = sp.csr_matrix((data["rating"].to_numpy()[mask], (user_codes[mask], item_codes[mask])), shape=shape)
    B = R.copy()
    B.data[:] = 1.0
    return R, B


def activity_groups(role, user_codes, m_all):
    """(train_counts, test_counts, eligible users, [low, medium, high] thirds, group label per user)."""
    train_counts = np.bincount(user_codes[role == 0], minlength=m_all)
    test_counts = np.bincount(user_codes[role == 2], minlength=m_all)
    eligible = np.where((train_counts >= MIN_TRAIN) & (test_counts >= MIN_TEST))[0]
    eligible = eligible[np.argsort(train_counts[eligible], kind="mergesort")]
    groups = np.array_split(eligible, len(GROUP_NAMES))
    if not (len(eligible) >= N_TARGETS and all(len(g) >= N_PER_GROUP for g in groups)):
        raise ValueError("fewer than 30 eligible target users")
    group_label = np.full(m_all, "", dtype=object)
    for label, members in zip(GROUP_NAMES, groups):
        group_label[members] = label
    return train_counts, test_counts, eligible, groups, group_label


def pick_targets(user_ids, train_counts, test_counts, groups, seed=SEED):
    """The 30 target users: 10 random users from each activity third."""
    rng = np.random.default_rng(seed)
    picked = np.concatenate([np.sort(rng.choice(g, size=N_PER_GROUP, replace=False)) for g in groups])
    return pd.DataFrame({"user_id": user_ids[picked], "activity_group": np.repeat(GROUP_NAMES, N_PER_GROUP),
                         "training_ratings": train_counts[picked], "test_ratings": test_counts[picked]})


def locate_targets(user_ids, targets):
    """Row position of every target user in the user dimension of the matrices."""
    ids = targets["user_id"].to_numpy()
    positions = np.searchsorted(user_ids, ids)
    if not (user_ids[np.minimum(positions, len(user_ids) - 1)] == ids).all():
        raise ValueError("a target user is not in the ratings data")
    return positions


def check_targets(targets, user_ids, train_counts, test_counts, group_label):
    """Verifies the target-user requirements and returns the target positions."""
    if not (len(targets) == N_TARGETS and targets["user_id"].is_unique):
        raise ValueError("target file must contain 30 distinct users")
    positions = locate_targets(user_ids, targets)
    if not ((train_counts[positions] >= MIN_TRAIN).all() and (test_counts[positions] >= MIN_TEST).all()):
        raise ValueError("a target user has fewer than 20 training or 10 test ratings")
    if not ((targets["training_ratings"].to_numpy() == train_counts[positions]).all()
            and (targets["test_ratings"].to_numpy() == test_counts[positions]).all()):
        raise ValueError("target file rating counts do not match the split")
    if not (targets["activity_group"].to_numpy() == group_label[positions]).all():
        raise ValueError("a target user's Low/Medium/High activity group does not match the group of its training-rating count")
    if not ((targets["activity_group"].value_counts() == N_PER_GROUP).all() and targets["activity_group"].nunique() == len(GROUP_NAMES)):
        raise ValueError("target users must be 10 low-, 10 medium- and 10 high-activity users")
    return positions


def load_shared_setup(root, data):
    """Section 2: reads the split and the target users saved by the Section 1 Part 2 script.
    Returns (role labels 'training'/'validation'/'test' per rating, targets table)."""
    candidates = [root / "results" / name / "shared_setup" for name in ("section 1 results", "section1 results", "section_1_results")]
    has_files = lambda d: (d / "split_assignments.csv").exists() and (d / "target_users.csv").exists()
    setup_dir = next((d for d in candidates if has_files(d)), None)
    if setup_dir is None:
        setup_dir = next((p for p in root.rglob("shared_setup") if p.is_dir() and has_files(p)), None)
    if setup_dir is None:
        raise ValueError("results/section 1 results/shared_setup/ is missing: run the Section 1 Part 2 script first")
    split = pd.read_csv(setup_dir / "split_assignments.csv")
    targets = pd.read_csv(setup_dir / "target_users.csv")
    if not (len(split) == len(data) and (split["user_id"].to_numpy() == data["user_id"].to_numpy()).all()
            and (split["book_id"].to_numpy() == data["book_id"].to_numpy()).all()):
        raise ValueError("the Section 1 split does not match the ratings data")
    if not (len(targets) == N_TARGETS and targets["user_id"].is_unique):
        raise ValueError("the Section 1 target file must contain 30 distinct users")
    return split["set"].to_numpy(), targets
