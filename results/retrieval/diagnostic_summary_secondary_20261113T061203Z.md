# RevCom Retrieval Diagnostic Report

- Created UTC: 2026-11-13T06:12:39.067627+00:00
- Split: secondary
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
| patch_bm25_score | 200 | 83.45499935093386 | 7544.88146588942 | 1530.036301679163 | 1022.5765326057565 |
| path_bm25_score | 200 | 0.0 | 15.051445208536196 | 4.024353580891006 | 3.3511545621912164 |
| import_bm25_score | 200 | 5.7709739419713575 | 233.087914932211 | 57.4790648817053 | 29.38000969613297 |
| combined_bm25_score | 200 | 88.50789078123987 | 3774.4394772754003 | 777.7212698901898 | 515.614418661646 |
| patch_similarity | 200 | 0.007120049913751972 | 0.6725573491928633 | 0.07695478040603831 | 0.039051086863583745 |

## Top-1 score distributions

| Score | Mean | Median | Minimum | Maximum |
|---|---:|---:|---:|---:|
| patch_bm25_score | 1568.1141968123088 | 1008.7564591928166 | 86.99496590322856 | 7438.387086431729 |
| path_bm25_score | 4.974966860340868 | 3.831768676087616 | 0.0 | 15.051445208536196 |
| import_bm25_score | 66.76541078461257 | 50.3980467341757 | 5.7709739419713575 | 214.62153635034264 |
| combined_bm25_score | 798.9026706211791 | 507.8923974058299 | 88.54757713421245 | 3721.1592798013025 |
| patch_similarity | 0.16567067973808508 | 0.0998906721570201 | 0.04871683340582862 | 0.6725573491928633 |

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
| ansible | 100 | 8 |
| django | 100 | 3 |
| elasticsearch | 100 | 3 |
| kafka | 100 | 5 |
| keras | 100 | 1 |

## Output files

- Predictions: `D:\RevCom-Reproduction\results\retrieval\diagnostic_predictions_secondary_20261113T061203Z.csv`
- JSON report: `D:\RevCom-Reproduction\results\retrieval\diagnostic_report_secondary_20261113T061203Z.json`
- Log: `D:\RevCom-Reproduction\experiments\logs\small_validation_secondary_20261113T061203Z.log`

## Important note

This is a sampled debugging experiment. It is not comparable to the paper's full evaluation results.
