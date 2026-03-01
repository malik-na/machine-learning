from pathlib import Path

from .calibrate import apply_temperature, load_calibration


def combine_probability(
    transformer_probability: float,
    fasttext_probability: float,
    transformer_weight: float = 0.85,
    ambiguity_margin: float = 0.08,
) -> float:
    if not (0.0 <= transformer_weight <= 1.0):
        raise ValueError("transformer_weight must be between 0 and 1")

    if abs(transformer_probability - 0.5) < ambiguity_margin:
        return transformer_weight * transformer_probability + (1.0 - transformer_weight) * fasttext_probability
    return transformer_probability


def combine_probabilities(
    transformer_probabilities: list[float],
    fasttext_probabilities: list[float],
    transformer_weight: float = 0.85,
    ambiguity_margin: float = 0.08,
) -> list[float]:
    if len(transformer_probabilities) != len(fasttext_probabilities):
        raise ValueError("Input probability lists must be same length")
    return [
        combine_probability(
            transformer_probability=t_prob,
            fasttext_probability=f_prob,
            transformer_weight=transformer_weight,
            ambiguity_margin=ambiguity_margin,
        )
        for t_prob, f_prob in zip(transformer_probabilities, fasttext_probabilities)
    ]


def predict_word_ensemble(
    word: str,
    transformer_model_path: Path,
    fasttext_model_path: Path,
    calibration_path: Path | None = None,
    transformer_weight: float = 0.85,
    ambiguity_margin: float = 0.08,
) -> tuple[int, float]:
    from .predict_fasttext import predict_word_fasttext
    from .predict_transformer import predict_word_transformer

    _label, transformer_probability = predict_word_transformer(word=word, model_path=transformer_model_path)
    _ft_label, fasttext_probability = predict_word_fasttext(word=word, model_path=fasttext_model_path)

    combined = combine_probability(
        transformer_probability=transformer_probability,
        fasttext_probability=fasttext_probability,
        transformer_weight=transformer_weight,
        ambiguity_margin=ambiguity_margin,
    )

    threshold = 0.5
    if calibration_path is not None:
        calibration = load_calibration(calibration_path)
        combined = apply_temperature(combined, calibration["temperature"])
        threshold = calibration["threshold"]

    return (1 if combined >= threshold else 0), float(combined)
