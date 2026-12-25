
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, ISRIStemmer


# ==========================================
# 1. Download Required NLTK Resources
# ==========================================

nltk.download("stopwords", quiet=True)


# ==========================================
# 2. Initialize Stemmers
# ==========================================

english_stemmer = PorterStemmer()
arabic_stemmer = ISRIStemmer()


# ==========================================
# 3. Load Stop Words
# ==========================================

english_stopwords = set(stopwords.words("english"))
arabic_stopwords = set(stopwords.words("arabic"))


# ==========================================
# 4. Arabic Normalization
# ==========================================

def normalize_arabic(text):

    # Normalize Alef variations
    text = re.sub("[إأآا]", "ا", text)

    # Normalize Ya
    text = re.sub("ى", "ي", text)

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        text
    )

    # Remove Tatweel
    text = text.replace("ـ", "")

    return text


# ==========================================
# 5. Tokenization
# ==========================================

def tokenize(text):

    # Keep Arabic and English words
    # Also keep numbers
    tokens = re.findall(
        r"[a-zA-Z]+|[\u0600-\u06FF]+|\d+",
        text
    )

    return tokens


# ==========================================
# 6. English Preprocessing
# ==========================================

def preprocess_english(text):

    text = text.lower()

    tokens = tokenize(text)

    processed_tokens = []

    for token in tokens:

        if token in english_stopwords:
            continue

        if len(token) <= 1:
            continue

        stemmed_token = english_stemmer.stem(token)

        processed_tokens.append(stemmed_token)

    return processed_tokens


# ==========================================
# 7. Arabic Preprocessing
# ==========================================

def preprocess_arabic(text):

    text = normalize_arabic(text)

    tokens = tokenize(text)

    processed_tokens = []

    for token in tokens:

        if token in arabic_stopwords:
            continue

        if len(token) <= 1:
            continue

        stemmed_token = arabic_stemmer.stem(token)

        processed_tokens.append(stemmed_token)

    return processed_tokens


# ==========================================
# 8. General Preprocessing Function
# ==========================================

def preprocess_document(text, language):

    if language == "Arabic":
        return preprocess_arabic(text)

    elif language == "English":
        return preprocess_english(text)

    else:
        raise ValueError(
            f"Unsupported language: {language}"
        )


# ==========================================
# 9. Quick Test
# ==========================================

if __name__ == "__main__":

    english_text = (
        "The researchers are studying "
        "artificial intelligence applications."
    )

    arabic_text = (
        "تُستخدم تقنيات الذكاء الاصطناعي "
        "في التطبيقات الطبية الحديثة."
    )

    print("English Result:")
    print(preprocess_document(english_text, "English"))

    print("\nArabic Result:")
    print(preprocess_document(arabic_text, "Arabic"))
