import inspect
from pathlib import Path

from src.lang_detect import download_dataset, pipeline, predict
from src.lang_detect.data_prep import build_dataset
from src.lang_detect.train import train_and_save


def test_manual_run_scripts_use_explicit_artifacts() -> None:
    root = Path(__file__).resolve().parents[1]
    run_fast = (root / "run_fast_model.sh").read_text(encoding="utf-8")
    run_model = (root / "run_model.sh").read_text(encoding="utf-8")

    assert "--model \"$ROOT_DIR/models/fasttext_model.bin\"" in run_fast
    assert "--model \"$ROOT_DIR/models/model.joblib\"" in run_model
    assert "--vectorizer \"$ROOT_DIR/models/vectorizer.joblib\"" in run_model


def test_strict_english_default_enabled() -> None:
    ds_sig = inspect.signature(download_dataset.build_wordfreq_dataset)
    pipe_sig = inspect.signature(pipeline.run_pipeline)
    assert ds_sig.parameters["strict_english"].default is True
    assert pipe_sig.parameters["strict_english"].default is True


def test_borrowed_words_not_in_english_when_strict(tmp_path: Path, monkeypatch) -> None:
    def fake_load_top_words(lang: str, n: int) -> list[str]:
        if lang == "en":
            return ["hello", "bonjour", "ciao"]
        if lang == "es":
            return ["hola", "bonjour"]
        if lang == "fr":
            return ["bonjour", "merci", "ciao"]
        return []

    monkeypatch.setattr(download_dataset, "_load_top_words", fake_load_top_words)

    english_out = tmp_path / "english.txt"
    non_english_out = tmp_path / "non_english.txt"
    metadata = download_dataset.build_wordfreq_dataset(
        english_count=10,
        non_english_per_lang=10,
        non_english_langs=["es", "fr"],
        strict_english=True,
        drop_overlap_both=True,
        live_augment=False,
        english_out=english_out,
        non_english_out=non_english_out,
    )

    english_words = set(english_out.read_text(encoding="utf-8").split())
    non_english_words = set(non_english_out.read_text(encoding="utf-8").split())

    assert "hello" in english_words
    assert "bonjour" not in english_words
    assert "ciao" not in english_words
    assert "bonjour" in non_english_words
    assert "ciao" in non_english_words
    assert metadata["strict_english"] is True


def test_predict_defaults_unchanged(tmp_path: Path, monkeypatch) -> None:
    english = tmp_path / "english.txt"
    non_english = tmp_path / "non_english.txt"
    dataset = tmp_path / "words.csv"
    model_path = tmp_path / "model.joblib"
    vectorizer_path = tmp_path / "vectorizer.joblib"

    english.write_text("hello\nbook\ncar\nhouse\n", encoding="utf-8")
    non_english.write_text("bonjour\nhola\nciao\nsayonara\n", encoding="utf-8")
    build_dataset(english, non_english, dataset)
    train_and_save(dataset, model_path, vectorizer_path, test_size=0.25, random_state=0)

    monkeypatch.setattr(
        predict,
        "resolve_active_artifact",
        lambda *_args, **_kwargs: (model_path, vectorizer_path),
    )

    label, probability = predict.predict_word("hello")
    assert label in (0, 1)
    assert 0.0 <= probability <= 1.0
