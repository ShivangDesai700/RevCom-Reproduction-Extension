# RevCom Retrieval Diagnostic Report

- Created UTC: 2026-11-13T06:13:15.686124+00:00
- Split: primary
- Status: PASS

## Experiment configuration

- Random seed: 8
- Sampled corpus records: 800
- Sampled query records: 20
- Candidate pool size: 10
- Top K: 10

## Score distributions

| Score | Count | Minimum | Maximum | Mean | Median |
|---|---:|---:|---:|---:|---:|
| patch_bm25_score | 200 | 83.72902467223794 | 10995.325892885836 | 1371.835379648574 | 513.1513245874012 |
| path_bm25_score | 200 | 0.0 | 21.36559006672231 | 3.419530359112257 | 2.980304276397165 |
| import_bm25_score | 200 | 6.681742254534956 | 278.34880328458655 | 57.325951291744985 | 28.412353660876406 |
| combined_bm25_score | 200 | 76.32806518939063 | 5517.452122522259 | 698.4087391903695 | 272.08718447748015 |
| patch_similarity | 200 | 0.0042781393106772715 | 0.5012968639471823 | 0.09069272721684353 | 0.051163067404366706 |

## Top-1 score distributions

| Score | Mean | Median | Minimum | Maximum |
|---|---:|---:|---:|---:|
| patch_bm25_score | 1364.5293407786323 | 485.4486716404243 | 90.41464548529358 | 10644.348518150764 |
| path_bm25_score | 3.200829107575867 | 2.980304276397165 | 0.0 | 7.277132764894782 |
| import_bm25_score | 59.04383626321179 | 31.391375803587948 | 9.88746026605601 | 254.05758571716171 |
| combined_bm25_score | 695.0336863742313 | 270.2812150148161 | 78.50650247054094 | 5340.898229466254 |
| patch_similarity | 0.17338646468959276 | 0.12517128852526024 | 0.04427333974975938 | 0.5012968639471823 |

## Missing values

| Column | Missing values |
|---|---:|
| query_id | 0 |
| query_project | 0 |
| query_gold_comment | 0 |
| query_patch | 0 |
| rank | 0 |
| candidate_id | 0 |
| candidate_project | 0 |
| recommended_comment | 0 |
| bm25_score | 0 |
| patch_similarity | 0 |
| patch_bm25_score | 0 |
| path_bm25_score | 0 |
| import_bm25_score | 0 |
| combined_bm25_score | 0 |
| candidate_patch | 0 |

## Validation checks

- expected_row_count: **PASS**
- valid_ranks: **PASS**
- finite_diagnostic_scores: **PASS**
- combined_score_matches_legacy_bm25_score: **PASS**
- candidate_ids_belong_to_sampled_corpus: **PASS**
- same_project_retrieval: **PASS**
- no_duplicate_query_candidate_pairs: **PASS**
- all_queries_have_expected_predictions: **PASS**
- no_missing_recommended_comments: **PASS**
- required_diagnostic_columns_present: **PASS**

## Project distribution

| Project | Corpus records | Query records |
|---|---:|---:|
| ansible | 100 | 6 |
| django | 100 | 5 |
| elasticsearch | 100 | 5 |
| kafka | 100 | 3 |
| keras | 100 | 1 |

## Output files

- Predictions: `D:\RevCom-Reproduction\results\retrieval\diagnostic_predictions_primary_20261113T061251Z.csv`
- JSON report: `D:\RevCom-Reproduction\results\retrieval\diagnostic_report_primary_20261113T061251Z.json`
- Log: `D:\RevCom-Reproduction\experiments\logs\small_validation_primary_20261113T061251Z.log`

## Important note

This is a sampled debugging experiment. It is not comparable to the paper's full evaluation results.
