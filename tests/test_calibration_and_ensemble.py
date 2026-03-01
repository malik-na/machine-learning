from src.lang_detect.calibrate import (
    apply_temperature,
    find_best_threshold,
    fit_temperature,
)
from src.lang_detect.ensemble_predict import combine_probability, combine_probabilities
from src.lang_detect.train_transformer import _load_dataset_rows


def test_apply_temperature_changes_confidence() -> None:
    base = 0.9
    cooler = apply_temperature(base, 0.7)
    warmer = apply_temperature(base, 1.5)
    assert cooler > base
    assert warmer < base


def test_find_best_threshold_on_synthetic_data() -> None:
    probabilities = [0.95, 0.9, 0.8, 0.3, 0.2, 0.1]
    labels = [1, 1, 1, 0, 0, 0]
    threshold, macro_f1 = find_best_threshold(probabilities, labels, min_threshold=0.1, max_threshold=0.9, step=0.05)
    assert 0.3 <= threshold <= 0.8
    assert macro_f1 >= 0.99


def test_fit_temperature_positive_and_stable() -> None:
    probabilities = [0.99, 0.97, 0.9, 0.3, 0.1, 0.05]
    labels = [1, 1, 1, 0, 0, 0]
    temperature = fit_temperature(probabilities, labels)
    assert temperature > 0
    assert 0.5 <= temperature <= 3.0


def test_ensemble_combines_only_ambiguous_region() -> None:
    confident = combine_probability(0.9, 0.1, transformer_weight=0.85, ambiguity_margin=0.08)
    ambiguous = combine_probability(0.52, 0.1, transformer_weight=0.85, ambiguity_margin=0.08)
    assert confident == 0.9
    assert ambiguous == 0.85 * 0.52 + 0.15 * 0.1


def test_ensemble_vectorized_shape() -> None:
    out = combine_probabilities([0.52, 0.9], [0.1, 0.2], transformer_weight=0.85, ambiguity_margin=0.08)
    assert len(out) == 2


def test_transformer_preprocessing_lowercases(tmp_path) -> None:
    dataset = tmp_path / "words.csv"
    dataset.write_text("word,label\nHello,1\nBONJOUR,0\n", encoding="utf-8")
    words, labels = _load_dataset_rows(dataset)
    assert words == ["hello", "bonjour"]
    assert labels == [1, 0]
