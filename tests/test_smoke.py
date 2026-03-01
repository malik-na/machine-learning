from pathlib import Path

from src.lang_detect.data_prep import build_dataset
from src.lang_detect.predict import predict_word
from src.lang_detect.train import train_and_save


def test_train_and_predict_smoke(tmp_path: Path) -> None:
    english = tmp_path / "english.txt"
    non_english = tmp_path / "non_english.txt"
    dataset = tmp_path / "words.csv"
    model_path = tmp_path / "model.joblib"
    vectorizer_path = tmp_path / "vectorizer.joblib"

    english.write_text("hello\nbook\ncar\nhouse\n", encoding="utf-8")
    non_english.write_text("bonjour\nhola\nciao\nsayonara\n", encoding="utf-8")

    build_dataset(english, non_english, dataset)
    metrics = train_and_save(dataset, model_path, vectorizer_path, test_size=0.25, random_state=0)

    assert 0.0 <= metrics["accuracy"] <= 1.0

    label, probability = predict_word("hello", model_path, vectorizer_path)
    assert label in (0, 1)
    assert 0.0 <= probability <= 1.0
