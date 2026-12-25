
import pandas as pd
import pytest

from src.search_engine import SearchEngine


@pytest.fixture
def search_engine():

    data = [
        {
            "doc_id": "EN-001",
            "language": "English",
            "text": "Machine learning is used in artificial intelligence."
        },
        {
            "doc_id": "EN-002",
            "language": "English",
            "text": "Machine learning algorithms analyze data."
        },
        {
            "doc_id": "EN-003",
            "language": "English",
            "text": "Computer networks connect different devices."
        },
        {
            "doc_id": "AR-001",
            "language": "Arabic",
            "text": "يستخدم الذكاء الاصطناعي في تحليل البيانات."
        },
        {
            "doc_id": "AR-002",
            "language": "Arabic",
            "text": "تساعد تقنيات التعلم الآلي في تحليل البيانات."
        }
    ]

    df = pd.DataFrame(data)

    return SearchEngine(df)


def test_search_returns_matching_documents(search_engine):

    results = search_engine.search(
        query="machine learning",
        language="English",
        top_k=5
    )

    assert not results.empty

    assert "EN-001" in results["doc_id"].values
    assert "EN-002" in results["doc_id"].values


def test_search_unknown_query_returns_empty(search_engine):

    results = search_engine.search(
        query="xyzabc",
        language="English"
    )

    assert results.empty


def test_search_results_are_sorted(search_engine):

    results = search_engine.search(
        query="machine learning",
        language="English",
        top_k=5
    )

    scores = results["similarity_score"].tolist()

    assert scores == sorted(scores, reverse=True)


def test_search_unsupported_language(search_engine):

    with pytest.raises(ValueError):

        search_engine.search(
            query="machine learning",
            language="French"
        )
