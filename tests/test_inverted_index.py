
from src.inverted_index import InvertedIndex


def test_add_document():
    index = InvertedIndex()

    index.add_document("doc_1", ["machine", "learning"])
    index.add_document("doc_2", ["machine", "data"])

    assert index.search("machine") == {"doc_1", "doc_2"}
    assert index.search("learning") == {"doc_1"}
    assert index.search("data") == {"doc_2"}


def test_search_unknown_word():
    index = InvertedIndex()

    index.add_document("doc_1", ["machine"])

    assert index.search("python") == set()


def test_duplicate_tokens():
    index = InvertedIndex()

    index.add_document("doc_1", ["machine", "machine"])

    assert index.search("machine") == {"doc_1"}
