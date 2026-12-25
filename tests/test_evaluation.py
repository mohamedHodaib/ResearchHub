
import pytest

from src.evaluation import (
    precision,
    recall,
    f1_score,
    precision_at_k
)


def test_precision():

    retrieved = ["DOC-1", "DOC-2", "DOC-3", "DOC-4", "DOC-5"]
    relevant = ["DOC-1", "DOC-3", "DOC-6", "DOC-7"]

    assert precision(retrieved, relevant) == 0.4


def test_recall():

    retrieved = ["DOC-1", "DOC-2", "DOC-3", "DOC-4", "DOC-5"]
    relevant = ["DOC-1", "DOC-3", "DOC-6", "DOC-7"]

    assert recall(retrieved, relevant) == 0.5


def test_f1_score():

    result = f1_score(0.4, 0.5)

    assert result == pytest.approx(0.444444, abs=0.00001)


def test_precision_at_k():

    retrieved = ["DOC-1", "DOC-2", "DOC-3", "DOC-4", "DOC-5"]
    relevant = ["DOC-1", "DOC-3", "DOC-6"]

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_precision_at_k_invalid_k():

    with pytest.raises(ValueError):
        precision_at_k(["DOC-1"], ["DOC-1"], 0)
