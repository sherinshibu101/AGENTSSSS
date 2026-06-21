from supportflow.evaluation import concept_coverage, response_abstained, retrieval_rank


def test_concept_coverage_rewards_correct_paraphrases() -> None:
    score = concept_coverage(
        "Card refunds take five to seven business days.",
        ["Approved card refunds normally appear within five to seven business days"],
    )

    assert score >= 0.65


def test_retrieval_rank_distinguishes_first_and_missing_results() -> None:
    documents = ["returns-v1", "delivery-v3", "refund-v2"]

    assert retrieval_rank(documents, "returns-v1") == 1
    assert retrieval_rank(documents, "refund-v2") == 3
    assert retrieval_rank(documents, "privacy-v1") == 0
    assert retrieval_rank(documents, None) is None


def test_abstention_detection_requires_an_uncertainty_phrase() -> None:
    assert response_abstained("I need more information about the payment method.") is True
    assert response_abstained("Card refunds take five business days.") is False
    assert response_abstained("For more information, read the refund policy.") is False
    assert response_abstained("I am unable to find that fee in our policies.") is True
