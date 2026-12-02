
"""Synthetic tests for RevCom BLEU and PP metrics."""

from src.revcom.evaluation.metrics import (
    perfect_prediction,
    official_sentence_bleu,
    word_tokenized_sentence_bleu,
    evaluate_dataset_bleu_pp,
)


def run_tests():

    print("=" * 60)
    print("REVCOM METRIC VALIDATION")
    print("=" * 60)

    # Test 1: Exact prediction
    gold = "The method handles missing values correctly."

    predictions = [
        "The method handles missing values correctly.",
        "Some unrelated recommendation.",
    ]

    pp = perfect_prediction(gold, predictions)

    assert pp == 1
    print("Test 1 PASS: Exact prediction detected.")

    # Test 2: No exact prediction
    predictions = [
        "This method processes the input.",
        "The system handles errors.",
    ]

    pp = perfect_prediction(gold, predictions)

    assert pp == 0
    print("Test 2 PASS: No exact prediction detected.")

    # Test 3: Whitespace normalization
    gold = "Fix   the   validation   error."

    predictions = [
        "Fix the validation error."
    ]

    pp = perfect_prediction(gold, predictions)

    assert pp == 1
    print("Test 3 PASS: Whitespace normalization works.")

    # Test 4: Exact-match BLEU
    gold = "Fix the validation error."

    score = official_sentence_bleu(gold, gold)

    assert abs(score - 1.0) < 1e-9
    print("Test 4 PASS: Exact-match BLEU equals 1.")

    # Test 5: BLEU diagnostic comparison
    prediction = "Fix the validation issue."

    official_score = official_sentence_bleu(
        gold, prediction
    )

    word_score = word_tokenized_sentence_bleu(
        gold, prediction
    )

    print("Official character-level BLEU:", official_score)
    print("Diagnostic word-level BLEU:", word_score)

    # Test 6: Dataset evaluation
    gold_comments = [
        "Fix the validation error.",
        "Add input checking.",
    ]

    prediction_groups = [
        [
            "Fix the validation error.",
            "Correct the validation issue.",
        ],
        [
            "Add input validation.",
            "Add input checking.",
        ],
    ]

    result = evaluate_dataset_bleu_pp(
        gold_comments,
        prediction_groups,
        k=2,
    )

    assert result["query_count"] == 2
    assert result["perfect_prediction_percentage"] == 100.0
    assert 0.0 <= result["bleu_official"] <= 1.0

    print("Test 6 PASS: Dataset evaluation works.")
    print()
    print("Dataset test result:")
    print(result)

    print()
    print("=" * 60)
    print("ALL METRIC TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
