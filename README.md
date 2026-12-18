# AIE425 Intelligent Recommender Systems — Assignment 1


| **Course / semester** | AIE425 Intelligent Recommender Systems, Fall Semester 26/27 |
| **Assignment** | Assignment: Neighborhood and Clustering-Based Collaborative Filtering Under 
Real-World Constraints |
| **Group** | Group 16 |
| **Repository** | `AIE425-Assignment-Group16` |

### Group members

|    Name     | Student ID|  Track  |
|-------------|-----------|---------|
| Reem Ahmed  | A20000375 | Track A |
| Mirna Walid | 223104705 | Track B |
| Judy Amr    | 223102556 | Track C |


---

## 1. Project overview

The assignment studies rating prediction on a sparse user–item matrix and examines when similarity-based collaborative filtering (CF) can be trusted.

| Section | Topic | What is implemented |
|    1    | Statistical analysis | DDataset profile (users,items,sparsity,ratings,behaviour); co-rating evidence (30 targets); cosine vs. Jaccard; high-sim/low-overlap counterexamples |
|    2    | Neighborhood-based CF | User-based CF (raw cosine, mean-centered cosine, Pearson); ranking-reversal cases; significance weighting `DS = min(n/β, 1)` with β ∈ {5, 10, 20, 40}; neighborhood size k ∈ {5, 10, 20, 40}; item-based CF with adjusted cosine (plus item raw cosine and item Pearson); consolidated comparison |
|    3    | Clustering-based CF | K-means user clustering (K ∈ {5, 10, 20}) with WCSS and sampled silhouette; neighbor preservation (NP@10) and boundary relaxation; theoretical pair-count reduction vs. measured similarity time; dense-matrix memory estimate |

---

## 2. Repository structure

```
AIE425-Assignment-Group16/
├── dataset/
│   └── ratings.csv                                   # Goodbooks-10k ratings (5,976,479 rows)
├── report/  
│   ├── AIE425_Assignment 1_Group16_Report.docx
│   └── AIE425_Assignment 1_Group16_Report.pdf
├── results/
│   ├── section 1 results/
│   │   ├── figures/
│   │   │   ├── global_rating_distribution.png
│   │   │   ├── same_average_different_behaviour.png
│   │   │   ├── section1_part2_cosine_vs_co_rated.png
│   │   │   └── user_activity_vs_average_rating.png
│   │   ├── section1_part1/
│   │   │   ├── book_statistics.csv
│   │   │   ├── global_rating_distribution.csv
│   │   │   ├── rater_category_activity.csv
│   │   │   ├── results.txt
│   │   │   ├── three_similar_average_users.csv
│   │   │   ├── three_users_rating_history_examples.csv
│   │   │   ├── top_10_percent_most_rated_books.csv
│   │   │   ├── user_statistics_with_categories.csv
│   │   │   └── user_statistics.csv
│   │   ├── section1_part2/
│   │   │   ├── all_pairs.csv
│   │   │   ├── five_counterexamples.csv
│   │   │   ├── results.txt
│   │   │   ├── task1_co_rating_per_target.csv
│   │   │   ├── task2_low_overlap_high_cosine.csv
│   │   │   ├── task3_high_overlap.csv
│   │   │   ├── task3_low_vs_high_comparison.csv
│   │   │   ├── task4_jaccard_selected_pairs.csv
│   │   │   ├── task5_cosine_by_overlap_group.csv
│   │   │   ├── task6_cosine_vs_jaccard.csv
│   │   │   └── task7_high_agreement_low_overlap.csv
│   │   └── shared_setup/
│   │       ├── split_assignments.csv
│   │       ├── split_summary.csv
│   │       └── target_users.csv
│   │
│   ├── section 2 results/
│   │   ├── part2_item_based/
│   │   │   ├── figures/
│   │   │   │   ├── case1_adjusted_cosine_vs_common_raters.png
│   │   │   │   ├── case1_item_vs_user_predictions.png
│   │   │   │   ├── case2_discounting_popular_vs_rare.png
│   │   │   │   ├── case2_mae_and_coverage_vs_beta.png
│   │   │   │   └── consolidated_mae_vs_k.png
│   │   │   ├── case1_all_common_requests.csv
│   │   │   ├── case1_candidate_summary.csv
│   │   │   ├── case1_difference_attribution.csv
│   │   │   ├── case1_difference_by_group.csv
│   │   │   ├── case1_item_vs_user_performance.csv
│   │   │   ├── case1_substantial_differences.csv
│   │   │   ├── case1_target_item_predictions.csv
│   │   │   ├── case1_target_item_similarities.csv.gz
│   │   │   ├── case1_target_items.csv
│   │   │   ├── case1_top10_reliability.csv
│   │   │   ├── case1_top10_similar_items.csv
│   │   │   ├── case1_worked_example.csv
│   │   │   ├── case2_best_user_vs_best_item.csv
│   │   │   ├── case2_common_raters_summary.csv
│   │   │   ├── case2_common_raters_target_items.csv.gz
│   │   │   ├── case2_discount_results_k10.csv
│   │   │   ├── case2_hard_threshold_coverage.csv
│   │   │   ├── case2_item_k_sweep.csv
│   │   │   ├── case2_negative_similarities.csv
│   │   │   ├── case2_popular_vs_rare.csv
│   │   │   ├── case2_top10_replacement_per_item.csv
│   │   │   ├── case2_top10_replacement_summary.csv
│   │   │   ├── consolidated_comparison_all_configurations.csv
│   │   │   ├── consolidated_comparison_headline.csv
│   │   │   ├── consolidated_computational_cost.csv
│   │   │   ├── consolidated_failure_cases.csv
│   │   │   ├── consolidated_neighbor_stability.csv
│   │   │   ├── item_based_config_grid.csv
│   │   │   ├── q210_real_pairs.csv
│   │   │   ├── q211_per_user_errors.csv
│   │   │   ├── q211_prediction_stability.csv
│   │   │   ├── results.txt
│   │   │   ├── split_summary.csv
│   │   │   └── target_users.csv
│   │   ├── case1_neighbor_overlap_all_targets.csv
│   │   ├── case1_performance.csv
│   │   ├── case1_ranking_reversal_cases.csv
│   │   ├── case1_top10_neighbors.csv
│   │   ├── case2_discount_results.csv
│   │   ├── case2_improved_worsened_examples.csv
│   │   ├── case2_negative_similarities.csv
│   │   ├── case2_neighbor_replacement.csv
│   │   ├── case3_neighborhood_size.csv
│   │   ├── case3_user_level.csv
│   │   └── results.txt
│   │
│   └── section 3 results/
│       ├── figures/
│       │   ├── section3_part1_silhouette.png
│       │   ├── section3_part1_wcss.png
│       │   └── section3_part3_theoretical_vs_measured.png
│       ├── confidence_record.txt
│       ├── section3_part1_cluster_profiles.csv
│       ├── section3_part1_cluster_sizes.csv
│       ├── section3_part1_clustering_results.csv
│       ├── section3_part1_results.txt
│       ├── section3_part2_average_NP10.csv
│       ├── section3_part2_boundary_relaxation.csv
│       ├── section3_part2_computational_cost.csv
│       ├── section3_part2_five_lowest_preservation_users.csv
│       ├── section3_part2_five_lowest_users_errors.csv
│       ├── section3_part2_global_top10_with_cluster.csv
│       ├── section3_part2_global_vs_cluster.csv
│       ├── section3_part2_K_preservation_comparison.csv
│       ├── section3_part2_preservation_error_correlations.csv
│       ├── section3_part2_preservation_vs_error.csv
│       ├── section3_part2_q35_cross_cluster_higher_sim.csv
│       ├── section3_part2_results.txt
│       ├── section3_part2_user_neighbor_preservation.csv
│       ├── section3_part3_cluster_comparison_counts.csv
│       ├── section3_part3_complexity_results.csv
│       ├── section3_part3_imbalance_analysis.csv
│       └── section3_part3_results.txt
|
├── section1_statistical_analysis/
│   ├── Reem Ahmed_A20000375_Section1_Part1.py        # dataset profile, rating distribution, user behaviour
│   └── Mirna walid_223104705_Section1_Part2.py       # co-rating evidence; creates shared split + 30 target users
|
├── section2_neighborhood_cf/
│   ├── user_based/
│   │   └── Judy Amr_223102556_user_based.py          # user-based CF: ranking reversal, discount, k study
│   ├── item_based/
│   │   └── Whole Group_item_based.py                 # item-based CF, consolidated comparison
│   └── significance_weighting/
│       └── Judy Amr_223102556_significance_weighting.py
|
├── section3_clustering_cf/
│   ├── kmeans/
│   │   └── Judy Amr_223102556_kmeans.py              # K-means, WCSS, silhouette, global vs. cluster CF
│   ├── neighbor_preservation/
│   │   └── Mirna Walid_223104705_neighbor_preservation.py
│   └── complexity/
│       └── Reem Ahmed_A20000375_complexity.py
|
├── utils/
|   ├────__pycache__/
│   |    ├── evaluation.cpython-313.pyc
|   |    └── experimental_setup.cpython-313.pyc
|   |    └── section2_common.cpython-313.pyc
|   |    └── section3_common.cpython-313.pyc
│   ├── experimental_setup.py    # cleaning, seed-425 split, sparse matrices, target-user selection (Sections 1–2)
│   ├── evaluation.py            # MAE / RMSE / coverage
│   ├── section2_common.py       # user-based CF engine and reporting helpers
│   └── section3_common.py       # Section 3 subset, similarity, K-means (scikit-learn), prediction
|
├── README.md
└── requirements.txt
```
---

## 3. Dataset

|               Property                  |                        Value                             |
|-----------------------------------------|----------------------------------------------------------|
| **Name**                                |             Goodbooks-10k (`ratings.csv`)                |
| **Source**                              |        https://github.com/zygmuntz/goodbooks-10k         |
| **Format**                              |           CSV header `user_id,book_id,rating`            |
| **Users**                               |                      53,424                              |
| **Items (books)**                       |                      10,000                              |
| **Rating records**                      |                    5,976,479                             |
| **Rating scale**                        |                   Integers 1–5                           |
| **Invalid / duplicate records removed** |      0 / 0 (policy: keep last if duplicates appear)      |
| **Possible cells (m × n)**              |                    534,240,000                           |
| **Density / sparsity**                  |              1.118688 % / 98.881312 %                    |
| **Ratings per user**                    | mean 111.87, std 26.07, min 19, median 111, max 200      |
| **Ratings per book**                    | mean 597.65, std 1,267.29, min 8, median 248, max 22,806 |
| **Global mean rating**                  |                         3.9199                           |

**Global rating distribution** (from `results/section 1 results/section1_part1/results.txt`):

|  Rating   |    1    |    2    |    3    |    4    |    5    |
|-----------|---------|---------|---------|---------|---------|
|   Count   | 124,195 | 359,257 |1,370,916|2,139,018|1,983,093|
| Share (%) | 2.08    | 6.01    |22.94    |35.79    |33.18    |

Skewness ≈ −0.722 (negatively skewed; peak at 4). Top 10 % of books receive 53.20 % of all ratings.
---

## 4. Experimental setup

### Sections 1–2 (`utils/experimental_setup.py`)

1. **Cleaning.** Invalid ratings (missing or outside 1–5) and duplicate user–book pairs are removed (0 found).  
2. **Sparse representation.** CSR rating matrix + 0/1 observation matrix; missing ratings are never stored as zero.  
3. **Split (seed 425).** `numpy.random.default_rng(425)`. 20 % of ratings → test (1,195,296); 20 % of the remainder → validation (956,237); rest → training (3,824,946 ≈ 64 %). Every test/validation user and item retains at least one training rating.  
4. **Target users.** Users with ≥ 20 training and ≥ 10 test ratings are stratified into Low / Medium / High activity thirds; 10 users drawn from each third (seed 425) → **30 target users**.  
5. **Evaluation requests.** 689 test and 543 validation requests belonging to the 30 targets. Parameters selected on validation; test used only for final reporting.  
6. **Refit.** Models are **not** refitted on the full 80 % (train + validation) after parameter selection; test predictions use the 64 % training matrix.

### Section 3 (`utils/section3_common.py`) — different experimental setup

- Subset: 1,800 most active users (≥ 8 ratings) × 1,200 most-rated books.  
- Per-user 20 % random test split (seed 425); at most 5,000 test ratings kept.  
- Feature construction and K-means use training ratings only.  
---

## 5. Implemented methods

### Section 1 — Statistical analysis

- Dataset statistics, per-user / per-item averages, density/sparsity, global rating distribution.  
- Rating-frequency characteristics and positivity bias.  
- Top-10 %-most-rated books and their share of ratings (53.20 %).  
- User categories (Strict / Moderate / Generous) by average rating.  
- Relationship between user activity and average rating.  
- Three users with nearly identical average ratings but different rating histories.  
- Co-rated item counts between each of the 30 targets and all candidates.  
- At least five low-overlap pairs with raw cosine = 1.0; higher-overlap comparison pairs; Jaccard similarity.  

Outputs: `results/section 1 results/section1_part1/`, `section1_part2/`, `shared_setup/`, `figures/`.

### Section 2 — Neighborhood-based CF

**User-based**

- Similarities computed on co-rated items only (minimum 2 co-ratings).  
- **Raw cosine**, **mean-centered cosine** (centering by each user’s complete training mean), **Pearson** (centering by means over the co-rated items only).  
- Prediction: weighted average of neighbor ratings (raw) or mean-centered deviations.  
- Only positive-similarity neighbors who rated the target item are used; k is a maximum; ties broken by more co-ratings, then smaller id.  
- Ranking-reversal cases documented.  
- Significance weighting: `s' = s · min(n/β, 1)`, β ∈ {5, 10, 20, 40}; k ∈ {5, 10, 20, 40}.  
- Hard-threshold variant reported for coverage effect.  

**Item-based**

- Adjusted cosine (user-mean centering over complete training history).  
- Item raw cosine and item Pearson also computed.  
- Same β and k grids; consolidated comparison across configurations.  

Outputs: `results/section 2 results/` and `part2_item_based/`.

### Section 3 — Clustering-based CF

**Important deviations from the official specification**

| Requirement | Actual implementation |
|-------------|-----------------------|
| Three user features: mean rating, log(1 + #ratings), rating std | High-dimensional vectors on the 250 most-rated books of the subset (row-wise mean-centering + L2 normalisation; unobserved entries treated as 0 after centering) |
| K ∈ {5, 10, 15, 20, 30, 50} | K ∈ {5, 10, 20} only |
| Student-implemented K-means | `sklearn.cluster.KMeans` (`random_state=425`, `n_init=10`, `max_iter=100`) |
| Same evaluation protocol as Section 2 | Different subset, split, and clipping (see Section 4) |

**What is implemented**

- WCSS (`inertia_`), sampled silhouette (up to 1,000 users, seed 425), cluster sizes.  
- Global vs. cluster-restricted user-based CF (mean-centered cosine, k ≤ 10).  
- Neighbor preservation NP@10; five users with lowest preservation; boundary relaxation (reserve 1 / 3 / 5 slots for cross-cluster neighbors).  
- Complexity: theoretical pair counts \(C_\text{global}=m(m-1)/2\), \(C_\text{cluster}=\sum m_c(m_c-1)/2\); measured similarity time; dense \(m\times m\times 8\)-byte memory estimate; imbalance analysis.  

Outputs: `results/section 3 results/` (part1/2/3 CSVs, results.txt, figures).

**Known inconsistency in saved outputs.** Section 3 Part 1 and Part 3 tables for K = 20 differ slightly (cluster MAE 0.742143 vs 0.742041; smallest cluster 52 vs 55). The files appear to come from separate runs; Part 2 is consistent with Part 3.

---
## 6. How to run

```bash
$env:PYTHONPATH = ".;utils"

# Section 1
python "section1_statistical_analysis/Reem Ahmed_A20000375_Section1_Part1.py"
python "section1_statistical_analysis/Mirna walid_223104705_Section1_Part2.py"

# Section 2
python "section2_neighborhood_cf/user_based/Judy Amr_223102556_user_based.py"
python "section2_neighborhood_cf/significance_weighting/Judy Amr_223102556_significance_weighting.py"
python "section2_neighborhood_cf/item_based/Whole Group_item_based.py"

# Section 3 (also needs utils on PYTHONPATH)
python "section3_clustering_cf/kmeans/Judy Amr_223102556_kmeans.py"
python "section3_clustering_cf/neighbor_preservation/Mirna Walid_223104705_neighbor_preservation.py"
python "section3_clustering_cf/complexity/Reem Ahmed_A20000375_complexity.py"
```

Re-running overwrites files under `results/`.

---

## 7. Generated results and output locations

|                             Content                     |                Location                         |
|---------------------------------------------------------|-------------------------------------------------|
| Dataset profile, rating distribution, user behaviour    | `results/section 1 results/section1_part1/`     |
| Co-rating evidence, counterexamples                     | `results/section 1 results/section1_part2/`     |
| Shared split + 30 target users                          | `results/section 1 results/shared_setup/`       |
| Section 1 figures                                       | `results/section 1 results/figures/`            |
| User-based CF, ranking reversal, discount, k-study      | `results/section 2 results/`                    |
| Item-based CF, consolidated comparison                  | `results/section 2 results/part2_item_based/`   |
| K-means, NP@10, complexity                              | `results/section 3 results/`                    |
| Figures (all sections)                                  | respective `figures/` sub-folders               |

**Confidence record.** The confidence record is generated automatically by the final Section 3 script (`section3_clustering_cf/complexity/Reem Ahmed_A20000375_complexity.py`) and saved to `results/section 3 results/confidence_record.txt`. It summarises the dataset split, target users, Section 2 consolidated comparison, and the verification/confidence assessment.
---

## 8. Reproducibility and limitations

- **Seed 425** is used for the split, target-user selection, K-means, and silhouette sampling.  
- **Execution order:** Section 1 Part 1 → Section 1 Part 2 → Section 2 scripts → Section 3 scripts.  
- Timings are hardware-dependent; counts, MAE, RMSE and coverage are deterministic given the seed.  
- Absolute Windows paths appear inside some saved `results.txt` logs; the code itself resolves the dataset relative to the repository.  
- Section 2 uses only 30 target users / 689 test requests; small metric differences should be interpreted with caution.  
- Section 3 results cannot be compared directly with Section 2 because of the different subset, split and clipping.  
- Models are not refitted on the combined training+validation set after parameter selection.  

---

## 9. Acknowledgments

The project uses NumPy, pandas, SciPy, Matplotlib and scikit-learn, and the Goodbooks-10k dataset (Zygmunt Zając). 
Course lecture notes supply the methodological basis for significance weighting.