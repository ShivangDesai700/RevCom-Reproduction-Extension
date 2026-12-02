
"""Evaluation metrics for RevCom.

Implements:
1. Perfect Prediction (PP)
2. BLEU using the official repository's behavior
3. Word-tokenized BLEU as a separate diagnostic

Semantic Similarity will be implemented separately.
"""

from nltk.translate import bleu_score


SMOOTHING = bleu_score.SmoothingFunction().method1


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace exactly as the official PP implementation."""

    return " ".join(str(text).split())


def perfect_prediction(gold: str, predictions: list[str]) -> int:
    """Return 1 if any prediction exactly matches the gold comment."""

    normalized_gold = normalize_whitespace(gold)

    for prediction in predictions:
        if normalize_whitespace(prediction) == normalized_gold:
            return 1

    return 0


def official_sentence_bleu(gold: str, prediction: str) -> float:
    """Reproduce the official repository's raw-string BLEU calculation.

    Important:
    The original script passes strings directly to sentence_bleu().
    NLTK therefore treats each string as a sequence of characters.
    This behavior is retained for strict reproduction.
    """

    return bleu_score.sentence_bleu(
        [gold],
        prediction,
        smoothing_function=SMOOTHING,
    )


def word_tokenized_sentence_bleu(
    gold: str,
    prediction: str,
) -> float:
    """Calculate conventional whitespace-tokenized BLEU.

    This is a diagnostic alternative, not the strict official result.
    """

    gold_tokens = str(gold).split()
    prediction_tokens = str(prediction).split()

    return bleu_score.sentence_bleu(
        [gold_tokens],
        prediction_tokens,
        smoothing_function=SMOOTHING,
    )


def best_bleu(
    gold: str,
    predictions: list[str],
    k: int,
    mode: str = "official",
) -> float:
    """Return the maximum BLEU among the first K predictions.

    Official behavior:
    Stop at the first exact match and retain its BLEU score.
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    if not predictions:
        raise ValueError("Predictions cannot be empty.")

    selected = predictions[:k]

    if mode not in {"official", "word"}:
        raise ValueError("mode must be 'official' or 'word'.")

    calculate_bleu = (
        official_sentence_bleu
        if mode == "official"
        else word_tokenized_sentence_bleu
    )

    best_score = 0.0
    normalized_gold = normalize_whitespace(gold)

    for prediction in selected:

        current_score = calculate_bleu(gold, prediction)

        if normalize_whitespace(prediction) == normalized_gold:
            best_score = current_score
            break

        if current_score > best_score:
            best_score = current_score

    return float(best_score)


def evaluate_query_bleu_pp(
    gold: str,
    predictions: list[str],
    k: int,
) -> dict:
    """Calculate PP and BLEU for one query at cutoff K."""

    selected = predictions[:k]

    return {
        "pp": perfect_prediction(gold, selected),
        "bleu_official": best_bleu(
            gold, selected, k, mode="official"
        ),
        "bleu_word_tokenized": best_bleu(
            gold, selected, k, mode="word"
        ),
    }


def evaluate_dataset_bleu_pp(
    gold_comments: list[str],
    prediction_groups: list[list[str]],
    k: int,
) -> dict:
    """Calculate mean BLEU and PP across multiple queries."""

    if len(gold_comments) != len(prediction_groups):
        raise ValueError(
            "Gold comment count and prediction group count differ."
        )

    if not gold_comments:
        raise ValueError("Evaluation dataset is empty.")

    query_results = []

    for gold, predictions in zip(
        gold_comments,
        prediction_groups,
    ):

        if not predictions:
            raise ValueError(
                "A query has no recommendations."
            )

        query_results.append(
            evaluate_query_bleu_pp(gold, predictions, k)
        )

    count = len(query_results)

    official_bleu_mean = (
        sum(item["bleu_official"] for item in query_results)
        / count
    )

    word_bleu_mean = (
        sum(item["bleu_word_tokenized"] for item in query_results)
        / count
    )

    pp_percentage = (
        sum(item["pp"] for item in query_results)
        / count
    ) * 100

    return {
        "k": k,
        "query_count": count,
        "perfect_prediction_percentage": pp_percentage,
        "bleu_official": official_bleu_mean,
        "bleu_word_tokenized": word_bleu_mean,
    }



def official_semantic_similarity(
    gold: str,
    predictions: list[str],
    k: int,
    embedding_manager,
) -> float:
    """Reproduce the official repository's SS calculation.

    The original implementation breaks on an exact match before
    encoding that matching prediction. This behavior is intentional
    here for strict reproduction.
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    if not predictions:
        raise ValueError("Predictions cannot be empty.")

    selected = predictions[:k]

    best_ss = 0.0

    normalized_gold = normalize_whitespace(gold)

    for prediction in selected:

        if normalize_whitespace(prediction) == normalized_gold:
            break

        current_ss = embedding_manager.similarity(
            gold,
            prediction,
        )

        if current_ss > best_ss:
            best_ss = current_ss

    return float(best_ss)


def corrected_semantic_similarity(
    gold: str,
    predictions: list[str],
    k: int,
    embedding_manager,
) -> float:
    """Calculate maximum SS across all Top-K predictions.

    Unlike the official implementation, exact matches are also
    included in semantic similarity calculation.
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    if not predictions:
        raise ValueError("Predictions cannot be empty.")

    selected = predictions[:k]

    embeddings = embedding_manager.encode_texts(
        [gold] + selected
    )

    gold_embedding = embeddings[0]

    similarities = [
        embedding_manager.cosine_similarity(
            gold_embedding,
            prediction_embedding,
        )
        for prediction_embedding in embeddings[1:]
    ]

    return float(max(similarities))


def evaluate_query_semantic_similarity(
    gold: str,
    predictions: list[str],
    k: int,
    embedding_manager,
) -> dict:
    """Calculate official and corrected SS for one query."""

    return {
        "ss_official": official_semantic_similarity(
            gold,
            predictions,
            k,
            embedding_manager,
        ),
        "ss_corrected": corrected_semantic_similarity(
            gold,
            predictions,
            k,
            embedding_manager,
        ),
    }

