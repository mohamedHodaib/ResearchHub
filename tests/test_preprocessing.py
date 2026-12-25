
from src.preprocessing import preprocess_document


def test_english_preprocessing():

    text = "The researchers are studying applications."

    result = preprocess_document(text, "English")

    assert isinstance(result, list)
    assert "the" not in result
    assert "research" in result


def test_arabic_preprocessing():

    text = "الذكاء الاصطناعي والتطبيقات الطبية"

    result = preprocess_document(text, "Arabic")

    assert isinstance(result, list)
    assert len(result) > 0


def test_unsupported_language():

    try:
        preprocess_document("Hello World", "French")
        assert False

    except ValueError:
        assert True
