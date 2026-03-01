import importlib


def build_vectorizer():
    module = importlib.import_module("sklearn.feature_extraction.text")
    return module.TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True)
