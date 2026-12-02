
from src.revcom.retrieval.tokenization import tokenize
from src.revcom.retrieval.bm25_ranker import BM25Ranker


def test_bm25_ranking_smoke():
    documents = [
        tokenize("fix authentication token validation"),
        tokenize("update database connection settings"),
        tokenize("fix authentication token expiration"),
    ]

    ranker = BM25Ranker(documents)

    query = tokenize("authentication token fix")
    ranked = ranker.top_k(query, k=3)

    assert len(ranked) == 3
    assert ranked[0][0] in (0, 2)
    assert ranked[0][1] > 0
    assert all(score >= 0 for _, score in ranked)
