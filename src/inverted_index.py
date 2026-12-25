
from collections import defaultdict


class InvertedIndex:

    def __init__(self):
        self.index = defaultdict(set)

    def add_document(self, doc_id, tokens):
        for token in tokens:
            self.index[token].add(doc_id)

    def search(self, token):
        return self.index.get(token, set())

    def get_index(self):
        return dict(self.index)


class BilingualInvertedIndex:

    def __init__(self):
        self.indexes = {
            "Arabic": InvertedIndex(),
            "English": InvertedIndex()
        }

    def add_document(self, doc_id, language, tokens):
        if language not in self.indexes:
            raise ValueError(f"Unsupported language: {language}")

        self.indexes[language].add_document(doc_id, tokens)

    def search(self, token, language):
        if language not in self.indexes:
            raise ValueError(f"Unsupported language: {language}")

        return self.indexes[language].search(token)

    def get_index(self, language):
        if language not in self.indexes:
            raise ValueError(f"Unsupported language: {language}")

        return self.indexes[language].get_index()
