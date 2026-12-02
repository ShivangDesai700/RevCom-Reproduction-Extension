
# RevCom Protocol Analysis

## 1. Paper protocol
- Corpus: 70% of instances.
- Query: remaining 30%.
- Multiple review comments for the same changed code are separate instances.
- Query instances must be kept distinct from corpus instances.
- Within-project and cross-project settings are evaluated.

## 2. Official repository findings
Reference files inspected:
- Script/utilities/prepare-data.py
- Script/RevCom/RevCom_script.py
- Script/RevCom/rev_configs.py
- Script/calculate-score/compute_score_script.py

### Within-project split
The preparation script contains:
- test_size=0.3
- shuffle=True
- random_state=8

It also contains code to prepare data separately for individual projects.

### Cross-project setup
The preparation code includes logic to use other projects as the corpus and a selected project as the test set. The paper describes cross-validation using combinations of three Java and three Python projects, with the remaining projects used for evaluation.

### Retrieval implementation
The reference RevCom script:
- Computes BM25 scores for patch text.
- Computes BM25 scores for file paths.
- Computes BM25 scores for import tokens.
- Combines scores with weights 0.5, 0.3, and 0.2.
- Uses Python SequenceMatcher to rerank the top 10 candidates.
- Saves predictions for Top-1, Top-3, Top-5, and Top-10.

### Evaluation
The reference scoring script calculates BLEU, perfect prediction, and semantic similarity.

## 3. Limitations and unresolved details
- The reference preparation code contains an inconsistent function call.
- Exact handling of duplicate patches and comment associations needs verification.
- The precise cross-validation folds must be documented.
- The reference scoring script specifies a CUDA device; our implementation must support CPU execution.
- The released code's behavior must be verified before claiming exact reproduction.

## 4. Implementation decisions
- All project implementation code will be written from scratch.
- The original CSV remains unchanged.
- No split will be created until the protocol is finalized.
- Each stage must save its configuration, logs, outputs, and validation report.
- Deviations from the original paper will be explicitly documented.
