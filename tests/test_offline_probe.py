from app.evaluation.offline_probe import ExtractiveChain, cases, token_f1


def test_probe_has_clustered_variants_and_one_empty_retrieval_case():
    examples = list(cases())
    topics = [case for case in examples if case["kind"] == "source-labelled variant"]
    empty = [case for case in examples if case["kind"] == "forced empty retrieval"]
    assert len(topics) == 50
    assert len({case["question"] for case in topics}) == 50
    assert all(sum(case["topic"] == i for case in topics) == 5 for i in range(1, 11))
    assert len(empty) == 1
    assert not empty[0]["sources"]


def test_extractive_probe_abstains_without_context():
    assert ExtractiveChain().invoke({"context": ""}) == (
        "I cannot answer from the provided evidence."
    )
    assert token_f1("same words", "same words") == 1
    assert token_f1("same words", "different") == 0
